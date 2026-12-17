"""Monitoring report builder: HTML (embedded Plotly) + JSON payload.

Sections: executive summary + recommendation, four-signal
status, drifted-feature table with plots, quality findings, multivariate
summary, performance before/after with CIs, stream timeline, challenger
comparison, methodology/thresholds, reproducibility block, and an Evidently
cross-check appendix. Everything rendered comes from persisted computations.
"""

import json
import platform
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sqlalchemy.orm import Session

from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import (
    Batch,
    ChallengerSnapshot,
    DriftRun,
    Prediction,
    Project,
    Recommendation,
    ReferenceDataset,
    Report,
    StreamEvent,
)
from modeldriftwatch.app.services.drift.numerical import DriftConfig, quantile_bin_edges
from modeldriftwatch.app.services.ingestion import read_parquet
from modeldriftwatch.app.services.performance.comparison import PerformanceConfig, compare_windows
from modeldriftwatch.app.services.performance.windows import (
    window_from_predictions,
    window_from_reference,
)
from modeldriftwatch.app.services.recommend.engine import build_inputs, evaluate_and_persist

TEMPLATE_DIR = Path(__file__).parent / "templates"


def _lib_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist in (
        "driftwatch",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "evidently",
        "river",
        "lightgbm",
    ):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = "not installed"
    return versions


def _feature_figures(
    reference_row: ReferenceDataset, batch: Batch, features: list[str]
) -> dict[str, str]:
    """Static Plotly HTML fragments (overlay histograms) for top drifted features.

    Plotly is optional at runtime (the slim Docker image omits it): without
    it, reports render without chart fragments instead of failing.
    """
    figures: dict[str, str] = {}
    if not features:
        return figures
    try:
        import plotly.graph_objects as go
    except ImportError:
        return figures
    try:
        ref_frame = read_parquet(reference_row.storage_path)
        cur_frame = read_parquet(batch.storage_path)
    except Exception:
        return figures
    stats_features = (reference_row.stats_json or {}).get("features", {})
    for feature in features[:3]:
        if feature not in ref_frame.columns or feature not in cur_frame.columns:
            continue
        ref_s, cur_s = ref_frame[feature], cur_frame[feature]
        if pd.api.types.is_numeric_dtype(ref_s) and pd.api.types.is_numeric_dtype(cur_s):
            ref_num = pd.to_numeric(ref_s, errors="coerce").dropna().to_numpy(dtype=float)
            cur_num = pd.to_numeric(cur_s, errors="coerce").dropna().to_numpy(dtype=float)
            cached = stats_features.get(feature, {}).get("bin_edges")
            inner = np.array(cached, dtype=float) if cached else quantile_bin_edges(ref_num, 10)
            edges = np.concatenate(([-np.inf], inner, [np.inf]))

            def props(values: np.ndarray, _edges: np.ndarray = edges) -> list[float]:
                counts, _ = np.histogram(values, bins=_edges)
                total = int(counts.sum())
                return [float(c) / total if total else 0.0 for c in counts]

            labels = [
                f"({lo}, {hi}]"
                for lo, hi in zip(
                    ["-inf", *[f"{v:.3g}" for v in inner]],
                    [*[f"{v:.3g}" for v in inner], "inf"],
                    strict=True,
                )
            ]
            ref_p, cur_p = props(ref_num), props(cur_num)
        else:
            cats = sorted(
                {str(v) for v in ref_s.dropna().unique()}
                | {str(v) for v in cur_s.dropna().unique()}
            )

            def cprops(s: pd.Series, _cats: list[str] = cats) -> list[float]:
                counts = s.astype(str).value_counts(normalize=True)
                return [float(counts.get(c, 0.0)) for c in _cats]

            labels, ref_p, cur_p = cats, cprops(ref_s.dropna()), cprops(cur_s.dropna())
        fig = go.Figure(
            data=[
                go.Bar(x=labels, y=ref_p, name="reference", opacity=0.75),
                go.Bar(x=labels, y=cur_p, name="current", opacity=0.65),
            ]
        )
        fig.update_layout(
            barmode="overlay",
            title=f"{feature}: reference vs current proportions",
            yaxis_title="share of rows",
            height=340,
            margin=dict(t=40, b=40, l=48, r=12),
        )
        figures[feature] = fig.to_html(full_html=False, include_plotlyjs=False)
    return figures


def _evidently_appendix(
    db: Session, reference_row: ReferenceDataset, batch: Batch, run: DriftRun
) -> dict[str, Any]:
    try:
        from modeldriftwatch.app.adapters.evidently_adapter import cross_check_ks_pvalues

        ref_frame = read_parquet(reference_row.storage_path)
        cur_frame = read_parquet(batch.storage_path)
        numeric_cols = [
            c
            for c in ref_frame.columns
            if c in cur_frame.columns and pd.api.types.is_numeric_dtype(ref_frame[c])
        ]
        evidently_p = cross_check_ks_pvalues(ref_frame, cur_frame, columns=numeric_cols)
        ours = {
            f.feature: f.p_value
            for f in run.feature_results
            if f.feature in evidently_p and f.p_value is not None
        }
        max_abs_diff = max(
            (abs(float(evidently_p[k]) - float(v)) for k, v in ours.items()), default=None
        )
        return {
            "available": True,
            "library": "evidently DataDriftPreset (ValueDrift, K-S p_value)",
            "max_abs_p_value_difference": max_abs_diff,
            "per_feature": {
                k: {"driftwatch": ours.get(k), "evidently": evidently_p.get(k)} for k in evidently_p
            },
        }
    except Exception as exc:  # appendix must never sink the report
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def build_report_payload(db: Session, project: Project, run: DriftRun) -> dict[str, Any]:
    """Assemble the JSON-serializable report payload for one drift run."""
    batch = db.get(Batch, run.batch_id)
    reference_row = (
        db.get(ReferenceDataset, run.reference_dataset_id) if run.reference_dataset_id else None
    )
    recommendation = (
        db.query(Recommendation)
        .filter_by(drift_run_id=run.id)
        .order_by(Recommendation.id.desc())
        .first()
    )
    if recommendation is None:
        recommendation = evaluate_and_persist(db, project, run)
    inputs = build_inputs(db, project, run)

    # Performance before/after with CIs (full 1000-resample comparison).
    performance: dict[str, Any] = {"status": inputs.performance_status}
    if batch is not None and inputs.n_labeled > 0:
        rows = db.query(Prediction).filter_by(batch_id=batch.id).order_by(Prediction.id).all()
        current = window_from_predictions(rows, project.task_type, label=f"batch {batch.id}")
        baseline, _ = window_from_reference(db, project.id)
        comparison = compare_windows(
            baseline, current, task_type=project.task_type, config=PerformanceConfig()
        )
        performance = comparison

    challengers = (
        db.query(ChallengerSnapshot)
        .filter_by(project_id=project.id)
        .order_by(ChallengerSnapshot.id.desc())
        .limit(10)
        .all()
    )
    stream_events = (
        db.query(StreamEvent)
        .filter_by(project_id=project.id)
        .order_by(StreamEvent.index_in_stream, StreamEvent.id)
        .limit(200)
        .all()
    )

    payload: dict[str, Any] = {
        "title": f"ModelDriftWatch monitoring report — {project.name}",
        "generated_at": datetime.now(UTC).isoformat(),
        "project": {"id": project.id, "name": project.name, "task_type": project.task_type},
        "drift_run": {
            "id": run.id,
            "batch_id": run.batch_id,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "dataset_drift": run.dataset_drift,
            "drifted_feature_share": run.drifted_feature_share,
            "low_confidence": run.low_confidence,
        },
        "executive_summary": {
            "action": recommendation.action,
            "secondary_actions": recommendation.secondary_actions,
            "severity": recommendation.severity,
            "confidence": recommendation.confidence,
            "summary": recommendation.summary,
            "evidence": recommendation.evidence,
            "why_not": recommendation.why_not,
            "rule_id": recommendation.rule_id,
        },
        "four_signals": {
            "data_drift": {
                "dataset_drift": run.dataset_drift,
                "drifted_feature_share": run.drifted_feature_share,
                "importance_weighted_share": inputs.importance_weighted_share,
            },
            "prediction_drift": run.prediction_drift,
            "concept_signal": {
                "error_stream_events": inputs.error_stream_events,
                "performance_status": inputs.performance_status,
                "note": "Concept drift is provable only with labels; error-stream events are hints.",
            },
            "measured_performance": performance,
        },
        "drifted_features": [
            {
                "feature": f.feature,
                "test": f.test,
                "statistic": f.statistic,
                "p_value": f.p_value,
                "p_value_adjusted": f.p_value_adjusted,
                "psi": f.psi,
                "effect_size": f.effect_size,
                "drifted": f.drifted,
                "severity": f.severity,
                "importance_weight": f.importance_weight,
                "unseen_category_rate": f.unseen_category_rate,
            }
            for f in run.feature_results
        ],
        "quality_findings": run.quality_findings or [],
        "multivariate": {
            "anomaly_rate": run.multivariate_anomaly_rate,
            "details": run.multivariate_details,
        },
        "performance": performance,
        "stream_events": [
            {
                "feature": e.feature,
                "detector": e.detector,
                "index": e.index_in_stream,
                "detected_at_value": e.detected_at_value,
                "params": e.params,
            }
            for e in stream_events
        ],
        "challengers": [
            {
                "id": c.id,
                "type": c.challenger_type,
                "rolling_metric": c.rolling_metric,
                "vs_champion_delta": c.vs_champion_delta,
                "n_labeled": c.n_labeled,
                "beats_champion": bool(c.metrics.get("beats_champion")),
                "primary_metric": c.metrics.get("primary_metric"),
            }
            for c in challengers
        ],
        "methodology": {
            "summary": (
                "Numerical: two-sample KS + PSI (10 reference-quantile bins, eps=1e-4) + "
                "Wasserstein effect size. Categorical: chi-square + PSI + unseen rate. "
                "Drifted requires BH-adjusted significance AND practical magnitude. "
                "See docs/methodology.md for full definitions and limitations."
            ),
            "thresholds": asdict(DriftConfig()),
        },
        "reproducibility": {
            "config_snapshot": run.config_snapshot,
            "library_versions": _lib_versions(),
            "data_hashes": {
                "reference_content_hash": reference_row.content_hash if reference_row else None,
                "batch_content_hash": batch.content_hash if batch else None,
            },
            "batch_rows": int(batch.row_count) if batch else None,
            "seed_note": "All randomness in ModelDriftWatch components is seeded and recorded where applicable.",
        },
    }
    if reference_row is not None and batch is not None:
        payload["evidently_appendix"] = _evidently_appendix(db, reference_row, batch, run)
    else:
        payload["evidently_appendix"] = {
            "available": False,
            "error": "reference/batch data unavailable",
        }
    return payload


def generate_report(
    db: Session, settings: Settings, project: Project, run: DriftRun, kind: str = "on_demand"
) -> list[Report]:
    """Build payload, render HTML + JSON files, persist report rows. Returns both rows."""
    payload = build_report_payload(db, project, run)
    batch = db.get(Batch, run.batch_id)
    reference_row = (
        db.get(ReferenceDataset, run.reference_dataset_id) if run.reference_dataset_id else None
    )

    figures: dict[str, str] = {}
    if reference_row is not None and batch is not None:
        drifted_names = [f["feature"] for f in payload["drifted_features"] if f["drifted"]]
        figures = _feature_figures(reference_row, batch, drifted_names)

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html", "j2"])
    )
    template = env.get_template("report.html.j2")
    html_text = template.render(report=payload, figures=figures)

    stamp = uuid.uuid4().hex[:12]
    out_dir = settings.storage_dir / "projects" / str(project.id) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"report_run{run.id}_{stamp}.html"
    json_path = out_dir / f"report_run{run.id}_{stamp}.json"
    html_path.write_text(html_text, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    rows = [
        Report(
            project_id=project.id,
            drift_run_id=run.id,
            kind=kind,
            format="html",
            storage_path=str(html_path),
        ),
        Report(
            project_id=project.id,
            drift_run_id=run.id,
            kind=kind,
            format="json",
            storage_path=str(json_path),
        ),
    ]
    db.add_all(rows)
    db.commit()
    for row in rows:
        db.refresh(row)
    return rows
