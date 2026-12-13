"""Recommendation engine: build inputs from persisted project state, persist result + alert.

Performance status comes from the bootstrap comparison (reference or
earliest labeled batch as baseline vs the drift run's batch); challenger
verdicts come from the latest challenger snapshots; stream counts from
``stream_events``. The engine itself is a pure function of
``RecommendationInputs`` (see rules.py) — this module only gathers evidence.
"""

import logging
from typing import Any

from sqlalchemy.orm import Session

from modeldriftwatch.app.db.models import (
    Alert,
    Batch,
    ChallengerSnapshot,
    DriftRun,
    Prediction,
    Project,
)
from modeldriftwatch.app.db.models import (
    Recommendation as RecommendationRow,
)
from modeldriftwatch.app.services.performance.comparison import PerformanceConfig, compare_windows
from modeldriftwatch.app.services.performance.windows import (
    window_from_predictions,
    window_from_reference,
)
from modeldriftwatch.app.services.recommend.rules import RecommendationInputs, evaluate

logger = logging.getLogger(__name__)


def _predictions_for_batch(db: Session, batch_id: int) -> list[Prediction]:
    return db.query(Prediction).filter_by(batch_id=batch_id).order_by(Prediction.id).all()


def _performance_for_run(
    db: Session, project: Project, run: DriftRun
) -> tuple[str, tuple[str, ...], float, int]:
    task_type = project.task_type
    current_rows = _predictions_for_batch(db, run.batch_id)
    current = window_from_predictions(current_rows, task_type, label=f"batch {run.batch_id}")
    n_labeled = int(len(current.y_true))
    coverage = float(n_labeled / len(current_rows)) if current_rows else 0.0
    delayed_note: tuple[str, ...] = ()
    source_batch_id = run.batch_id
    if n_labeled == 0:
        # Delayed-label lag: the latest batch is unlabeled yet, but an older
        # batch may already have labels. Fall back to the most recent labeled
        # batch so measured degradation is not invisible (Elec2 case study,
        # RETRAIN never fired because evaluation always targeted
        # the still-unlabeled newest batch).
        candidates = (
            db.query(Batch)
            .filter_by(project_id=project.id)
            .filter(Batch.id != run.batch_id)
            .order_by(Batch.id.desc())
            .all()
        )
        for cand in candidates:
            cand_rows = _predictions_for_batch(db, cand.id)
            cand_window = window_from_predictions(cand_rows, task_type, label=f"batch {cand.id}")
            if len(cand_window.y_true) >= 1:
                current = cand_window
                source_batch_id = cand.id
                current_rows = cand_rows
                n_labeled = int(len(cand_window.y_true))
                coverage = float(n_labeled / len(cand_rows)) if cand_rows else 0.0
                delayed_note = (
                    f"Labels for batch {run.batch_id} have not arrived yet; measured "
                    f"performance uses most recent labeled batch {cand.id} (delayed labels).",
                )
                break
        if n_labeled == 0:
            return "unavailable", (), coverage, 0

    baseline, _ = window_from_reference(db, project.id)
    if len(baseline.y_true) == 0:
        # Fall back to the earliest other labeled batch as baseline.
        batches = db.query(Batch).filter_by(project_id=project.id).order_by(Batch.id).all()
        for cand in batches:
            if cand.id == source_batch_id:
                continue
            rows = _predictions_for_batch(db, cand.id)
            win = window_from_predictions(rows, task_type, label=f"batch {cand.id}")
            if len(win.y_true) >= 1:
                baseline = win
                break
    if len(baseline.y_true) == 0:
        return (
            "unavailable",
            ("No labeled baseline window (reference has no target/prediction).",),
            coverage,
            n_labeled,
        )

    comparison = compare_windows(
        baseline,
        current,
        task_type=task_type,
        config=PerformanceConfig(n_bootstrap=500),
    )
    evidence: list[str] = [*delayed_note]
    primary = comparison.get("primary_metric", "")
    delta = (comparison.get("deltas") or {}).get(primary, {})
    if delta.get("delta") is not None:
        lo, hi = delta.get("ci_low"), delta.get("ci_high")
        evidence.append(
            f"{primary} changed by {delta['delta']:.4g} (95% CI [{lo}, {hi}]) "
            f"on {n_labeled} labeled rows, label coverage {coverage:.0%}."
        )
    evidence.append(comparison.get("reason", ""))
    return (
        str(comparison.get("status", "unavailable")),
        tuple(e for e in evidence if e),
        coverage,
        n_labeled,
    )


def build_inputs(db: Session, project: Project, run: DriftRun) -> RecommendationInputs:
    drifted = [f for f in run.feature_results if f.drifted]
    drifted_features = tuple(
        {
            "feature": f.feature,
            "psi": f.psi,
            "severity": f.severity,
            "importance_weight": f.importance_weight,
        }
        for f in sorted(drifted, key=lambda x: -(x.psi or 0.0))
    )
    total_importance = sum(f.importance_weight for f in run.feature_results)
    weighted_share = (
        sum(f.importance_weight for f in drifted) / total_importance
        if total_importance > 0
        else 0.0
    )
    prediction_drift = bool(
        run.prediction_drift
        and any(feat.get("drifted") for feat in run.prediction_drift.get("features", []))
    )
    multi_p = None
    if run.multivariate_details:
        multi_p = run.multivariate_details.get("binomial_p_value")

    from modeldriftwatch.app.db.models import StreamEvent

    events = db.query(StreamEvent).filter_by(project_id=project.id).all()
    feature_events = sum(1 for e in events if e.feature != "__error__")
    error_events = sum(1 for e in events if e.feature == "__error__")

    # Latest challenger verdicts per type.
    challenger_beats: list[dict[str, Any]] = []
    challenger_evaluated = False
    for ctype in ("river", "lgbm"):
        snap = (
            db.query(ChallengerSnapshot)
            .filter_by(project_id=project.id, challenger_type=ctype)
            .order_by(ChallengerSnapshot.id.desc())
            .first()
        )
        if snap is not None:
            challenger_evaluated = True
        if snap is not None and snap.metrics.get("beats_champion"):
            challenger_beats.append(
                {
                    "type": ctype,
                    "vs_champion_delta": snap.metrics.get("vs_champion_delta"),
                    "primary_metric": snap.metrics.get("primary_metric"),
                }
            )

    perf_status, perf_evidence, coverage, n_labeled = _performance_for_run(db, project, run)
    batch = db.get(Batch, run.batch_id)
    return RecommendationInputs(
        dataset_drift=bool(run.dataset_drift),
        drifted_feature_share=float(run.drifted_feature_share or 0.0),
        importance_weighted_share=float(weighted_share),
        drifted_features=drifted_features,
        prediction_drift=prediction_drift,
        multivariate_anomaly_rate=run.multivariate_anomaly_rate,
        multivariate_p_value=float(multi_p) if isinstance(multi_p, (int, float)) else None,
        quality_findings=tuple(run.quality_findings or []),
        feature_stream_events=feature_events,
        error_stream_events=error_events,
        label_coverage=coverage,
        n_labeled=n_labeled,
        batch_rows=int(batch.row_count) if batch else 0,
        performance_status=perf_status,
        performance_evidence=perf_evidence,
        challenger_beats=tuple(challenger_beats),
        challenger_evaluated=challenger_evaluated,
        low_confidence=bool(run.low_confidence),
    )


def _dispatch_webhook_background(
    session_factory: Any,
    settings: Any,
    project_id: int,
    recommendation_id: int,
    previous_action: str | None,
) -> None:
    """Background webhook dispatch: own session, retry sleeps off request path."""
    try:
        from modeldriftwatch.app.db.models import Project as _Project
        from modeldriftwatch.app.services.alerts.webhook import dispatch_webhook

        session = session_factory()
        try:
            project = session.get(_Project, project_id)
            rec = session.get(RecommendationRow, recommendation_id)
            if project is not None and rec is not None:
                dispatch_webhook(session, settings, project, rec, previous_action)
        finally:
            session.close()
    except Exception:
        logger.exception(
            "background webhook dispatch failed for recommendation %s", recommendation_id
        )


def evaluate_and_persist(
    db: Session,
    project: Project,
    run: DriftRun,
    settings: Any = None,
) -> RecommendationRow:
    """Evaluate rules for a drift run, persist recommendation (+ alert when warranted)."""
    from modeldriftwatch.app.config import Settings, get_settings

    resolved: Settings = settings if isinstance(settings, Settings) else get_settings()
    previous = (
        db.query(RecommendationRow)
        .filter_by(project_id=project.id)
        .order_by(RecommendationRow.id.desc())
        .first()
    )
    previous_action = previous.action if previous is not None else None
    inputs = build_inputs(db, project, run)
    rec = evaluate(inputs)
    row = RecommendationRow(
        project_id=project.id,
        drift_run_id=run.id,
        action=rec.action,
        secondary_actions=rec.secondary_actions or None,
        severity=rec.severity,
        confidence=rec.confidence,
        summary=rec.summary,
        evidence=rec.evidence,
        why_not=rec.why_not or None,
        rule_id=rec.rule_id,
    )
    db.add(row)
    db.flush()
    if rec.severity in {"WARNING", "CRITICAL"}:
        db.add(
            Alert(
                project_id=project.id,
                recommendation_id=row.id,
                level=rec.severity,
                message=f"[{rec.action}] {rec.summary}",
            )
        )
    db.commit()
    db.refresh(row)
    # Webhook escalation alert: a per-project config (when enabled) overrides
    # the global env webhook; delivery failure must never fail this write.
    try:
        from modeldriftwatch.app.db.models import ProjectWebhookConfig
        from modeldriftwatch.app.services.alerts.webhook import dispatch_webhook

        effective = resolved
        config = db.query(ProjectWebhookConfig).filter_by(project_id=project.id).first()
        if config is not None and config.enabled and config.url:
            # Per-project URL only; the signing secret stays env-only (global).
            effective = resolved.model_copy(update={"webhook_url": config.url})
        if effective.webhook_url:
            if resolved.webhook_background_dispatch:
                import threading

                from sqlalchemy.orm import sessionmaker as _sessionmaker

                factory = _sessionmaker(bind=db.get_bind(), expire_on_commit=False)
                threading.Thread(
                    target=_dispatch_webhook_background,
                    args=(factory, effective, project.id, row.id, previous_action),
                    daemon=True,
                ).start()
            else:
                dispatch_webhook(db, effective, project, row, previous_action)
    except Exception:
        logger.exception("webhook dispatch failed for recommendation %s", row.id)
    return row
