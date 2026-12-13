"""Explainable recommendation rules (ordered decision table; see docs/methodology.md).

Ordered rules — first match wins. Every rule returns an action, severity,
confidence, summary, evidence strings and *why-not* notes. The engine never
claims performance degradation without labels, and never recommends RETRAIN
from drift alone: retrain requires measured degradation (rule degraded+drift)
or a challenger that beats the champion by the configured margin.
"""

from dataclasses import dataclass, field
from typing import Any

SEVERITIES = ("OK", "WATCH", "WARNING", "CRITICAL")
LOW_LABEL_COVERAGE = 0.20
MINOR_IMPORTANCE_SHARE = 0.20


@dataclass(frozen=True)
class RecommendationInputs:
    dataset_drift: bool = False
    drifted_feature_share: float = 0.0
    importance_weighted_share: float = 0.0
    drifted_features: tuple[dict[str, Any], ...] = ()
    prediction_drift: bool = False
    multivariate_anomaly_rate: float | None = None
    multivariate_p_value: float | None = None
    quality_findings: tuple[dict[str, Any], ...] = ()
    feature_stream_events: int = 0
    error_stream_events: int = 0
    label_coverage: float = 0.0
    n_labeled: int = 0
    batch_rows: int = 0
    performance_status: str = (
        "unavailable"  # degraded|improved|no_significant_change|insufficient_labels|unavailable
    )
    performance_evidence: tuple[str, ...] = ()
    challenger_beats: tuple[dict[str, Any], ...] = ()
    # A challenger snapshot exists but did not beat the champion (R4 tiering).
    challenger_evaluated: bool = False
    low_confidence: bool = False


@dataclass(frozen=True)
class Recommendation:
    action: str
    severity: str
    confidence: float
    summary: str
    evidence: list[str] = field(default_factory=list)
    why_not: list[str] = field(default_factory=list)
    secondary_actions: list[str] = field(default_factory=list)
    rule_id: str = ""


def _confidence(base: float, inputs: RecommendationInputs, uses_labels: bool) -> float:
    factor = 1.0
    if inputs.batch_rows and inputs.batch_rows < 1000:
        factor *= 0.85
    if uses_labels:
        factor *= 0.55 + 0.45 * max(0.0, min(1.0, inputs.label_coverage))
    signals = sum(
        [
            inputs.dataset_drift,
            inputs.prediction_drift,
            inputs.multivariate_anomaly_rate is not None
            and inputs.multivariate_anomaly_rate > 0.05,
            inputs.error_stream_events > 0,
        ]
    )
    if signals >= 3:
        factor *= 1.05
    return round(max(0.05, min(0.98, base * factor)), 3)


def _drift_evidence(inputs: RecommendationInputs) -> list[str]:
    evidence: list[str] = []
    if inputs.drifted_features:
        parts = []
        for feat in inputs.drifted_features[:3]:
            psi = feat.get("psi")
            parts.append(
                f"`{feat.get('feature')}` (PSI {psi:.2f}, severity {feat.get('severity', '?')})"
                if isinstance(psi, (int, float))
                else f"`{feat.get('feature')}`"
            )
        evidence.append(
            f"{len(inputs.drifted_features)} feature(s) drifted, including {', '.join(parts)}; "
            f"drifted share {inputs.drifted_feature_share:.0%}, "
            f"importance-weighted {inputs.importance_weighted_share:.0%}."
        )
    elif inputs.dataset_drift:
        evidence.append(
            f"Dataset drift detected (drifted share {inputs.drifted_feature_share:.0%})."
        )
    if inputs.prediction_drift:
        evidence.append("Prediction drift detected (output distribution changed vs reference).")
    if inputs.multivariate_anomaly_rate is not None:
        ptxt = (
            f", binomial p={inputs.multivariate_p_value:.3g}"
            if inputs.multivariate_p_value is not None
            else ""
        )
        evidence.append(f"Multivariate anomaly rate {inputs.multivariate_anomaly_rate:.1%}{ptxt}.")
    if inputs.feature_stream_events:
        evidence.append(f"{inputs.feature_stream_events} feature ADWIN stream event(s) recorded.")
    if inputs.error_stream_events:
        evidence.append(
            f"{inputs.error_stream_events} error-stream detection(s) recorded (concept-drift hint)."
        )
    evidence.extend(inputs.performance_evidence)
    if inputs.n_labeled or inputs.label_coverage:
        evidence.append(
            f"Label coverage {inputs.label_coverage:.0%} ({inputs.n_labeled} labeled rows)."
        )
    for finding in inputs.quality_findings[:3]:
        evidence.append(f"Quality: {finding.get('message', finding.get('check', 'finding'))}")
    for chall in inputs.challenger_beats:
        evidence.append(
            f"Challenger '{chall.get('type')}' beats champion by {chall.get('vs_champion_delta')} "
            f"on {chall.get('primary_metric')}."
        )
    return evidence


def _why_not_retrain(inputs: RecommendationInputs, extra: str | None = None) -> list[str]:
    notes: list[str] = []
    if inputs.performance_status != "degraded":
        notes.append(
            "Not recommending RETRAIN because measured performance has not significantly "
            "degraded — drift alone is not degradation."
        )
    if inputs.dataset_drift is False and inputs.performance_status == "degraded":
        notes.append(
            "Not recommending RETRAIN yet because there is no input drift to explain the drop "
            "and no challenger has confirmed a better model."
        )
    if extra:
        notes.append(extra)
    return notes


def evaluate(inputs: RecommendationInputs) -> Recommendation:
    """Apply the ordered rule table. First matching rule wins."""
    degraded = inputs.performance_status == "degraded"
    labels_insufficient = (
        inputs.performance_status in {"insufficient_labels", "unavailable"}
        or inputs.label_coverage < LOW_LABEL_COVERAGE
    )
    quality_critical = [f for f in inputs.quality_findings if f.get("severity") == "critical"]
    quality_any = list(inputs.quality_findings)
    has_high_drift = any(f.get("severity") == "high" for f in inputs.drifted_features)
    any_signal = bool(
        inputs.dataset_drift
        or inputs.drifted_features
        or inputs.drifted_feature_share > 0
        or inputs.prediction_drift
        or (
            inputs.multivariate_anomaly_rate is not None and inputs.multivariate_anomaly_rate > 0.05
        )
        or inputs.feature_stream_events
        or inputs.error_stream_events
    )
    # Pipeline-break quality checks (out-of-range is drift evidence, not a break:
    # ordinary large drift legitimately puts values outside the reference envelope).
    pipeline_break_checks = {
        "schema_missing_columns",
        "schema_extra_columns",
        "dtype_change",
        "missing_rate_change",
        "constant_column",
        "duplicate_rate_change",
    }
    quality_break = [f for f in quality_any if f.get("check") in pipeline_break_checks]

    # R1: too little evidence to act.
    if inputs.low_confidence:
        return Recommendation(
            action="MONITOR",
            severity="WATCH",
            confidence=_confidence(0.45, inputs, uses_labels=False),
            summary="Batch is too small for a confident drift verdict; keep monitoring.",
            evidence=_drift_evidence(inputs)
            + [
                f"Batch has only {inputs.batch_rows} rows (below the minimum for confident alerts)."
            ],
            why_not=[
                "Not escalating because the batch is below the minimum sample size for confident drift calls."
            ],
            rule_id="R1_low_confidence",
        )

    # R2: challenger confirmed better on enough labels. When drift+degradation
    # also hold, R4a below owns the verdict (it keeps the CRITICAL severity
    # the degradation warrants and records the challenger validation).
    if inputs.challenger_beats and not (degraded and inputs.dataset_drift):
        best = inputs.challenger_beats[0]
        return Recommendation(
            action="RETRAIN",
            severity="WARNING",
            confidence=_confidence(0.8, inputs, uses_labels=True),
            summary=f"{best.get('type')} challenger beats the champion — retrain/promote that strategy.",
            evidence=_drift_evidence(inputs),
            why_not=[],
            rule_id="R2_challenger_beats",
        )

    # R3: pipeline broken (critical quality) — fix data before any modeling decision.
    if quality_critical:
        return Recommendation(
            action="INVESTIGATE",
            severity="CRITICAL",
            confidence=_confidence(0.9, inputs, uses_labels=False),
            summary="Critical data-quality break detected; fix the pipeline before trusting drift or performance signals.",
            evidence=_drift_evidence(inputs),
            why_not=[
                "Not recommending RETRAIN until the pipeline break is fixed — retraining on broken data encodes the bug."
            ],
            rule_id="R3_quality_critical",
        )

    # R4: drift AND measured degradation — two-tier RETRAIN (design-proposals
    # Option C). The degradation signal always fires RETRAIN; the tier records
    # whether a challenger has validated a remedy:
    #   R4a validated   — a challenger beats the champion (evidence below).
    #   R4b unvalidated — no challenger has beaten the champion yet; the copy
    #                     recommends validating with a challenger run before
    #                     promoting a retrained model. (Case studies: window
    #                     challengers underperformed frozen models on both
    #                     Elec2 and INSECTS, so gating RETRAIN on a victory
    #                     would have suppressed every true RETRAIN.)
    if degraded and inputs.dataset_drift:
        if inputs.challenger_beats:
            return Recommendation(
                action="RETRAIN",
                severity="CRITICAL" if has_high_drift else "WARNING",
                confidence=_confidence(0.9, inputs, uses_labels=True),
                summary=(
                    "Input drift coincides with significant measured performance degradation, "
                    "and a challenger beats the champion — retrain/promote the validated "
                    "challenger strategy."
                ),
                evidence=_drift_evidence(inputs)
                + [
                    "R4a (validated): a challenger has beaten the champion on the "
                    "primary metric; the remedy is validated before promotion."
                ],
                why_not=[],
                rule_id="R4a_drift_degraded_challenger_validated",
            )
        if inputs.challenger_evaluated:
            tier_note = (
                "R4b (unvalidated): a challenger has been evaluated but did not beat "
                "the frozen champion — RETRAIN rests on the measured degradation "
                "alone; validate a new model before promotion."
            )
            b_summary = (
                "Input drift coincides with significant measured performance degradation "
                "— retrain recommended on degradation evidence; no evaluated challenger "
                "beat the champion, so validate a new model before promotion."
            )
        else:
            tier_note = (
                "R4b (unvalidated): no challenger has been evaluated yet — RETRAIN "
                "rests on the measured degradation alone; run a challenger "
                "(river/lightgbm) to validate a remedy before promotion."
            )
            b_summary = (
                "Input drift coincides with significant measured performance degradation "
                "— retrain recommended on degradation evidence; run a challenger first "
                "to validate a remedy before promotion."
            )
        return Recommendation(
            action="RETRAIN",
            severity="CRITICAL" if has_high_drift else "WARNING",
            confidence=_confidence(0.9, inputs, uses_labels=True),
            summary=b_summary,
            evidence=_drift_evidence(inputs) + [tier_note],
            why_not=[],
            rule_id="R4b_drift_degraded_unvalidated",
        )

    # R5: degradation with no input drift — suspect concept drift / labels / upstream.
    if degraded and not inputs.dataset_drift:
        return Recommendation(
            action="INVESTIGATE",
            severity="WARNING",
            confidence=_confidence(0.75, inputs, uses_labels=True),
            summary="Performance degraded with no visible input drift — suspect concept drift, a label problem, or an upstream change.",
            evidence=_drift_evidence(inputs),
            why_not=_why_not_retrain(inputs),
            rule_id="R5_degraded_no_drift",
        )

    # R6: non-critical pipeline break (missing spike, dtype change, constant column...).
    if quality_break:
        return Recommendation(
            action="INVESTIGATE",
            severity="WARNING",
            confidence=_confidence(0.8, inputs, uses_labels=False),
            summary="Data-quality issue detected; fix the pipeline before retraining or collecting labels against it.",
            evidence=_drift_evidence(inputs),
            why_not=[
                "Not recommending RETRAIN because a pipeline/data fix may remove the apparent drift."
            ],
            rule_id="R6_quality_break",
        )

    # R7: error-stream hint without a confirmed performance verdict.
    if inputs.error_stream_events and not degraded:
        return Recommendation(
            action="INVESTIGATE",
            severity="WARNING",
            confidence=_confidence(0.6, inputs, uses_labels=True),
            summary="Error-stream detectors fired — possible concept drift; investigate with fresh labels before retraining.",
            evidence=_drift_evidence(inputs),
            why_not=_why_not_retrain(inputs),
            rule_id="R7_error_stream_hint",
        )

    # R8: minor drift confined to low-importance features.
    minor = (
        any_signal
        and inputs.importance_weighted_share < MINOR_IMPORTANCE_SHARE
        and not has_high_drift
    )
    if minor:
        return Recommendation(
            action="MONITOR",
            severity="WATCH",
            confidence=_confidence(0.65, inputs, uses_labels=True),
            summary="Only minor drift in low-importance features; monitor without acting.",
            evidence=_drift_evidence(inputs),
            why_not=_why_not_retrain(inputs),
            rule_id="R8_minor_low_importance",
        )

    # R9: real drift but labels missing/thin — drift is not degradation.
    if any_signal and labels_insufficient:
        return Recommendation(
            action="COLLECT_LABELS",
            severity="WARNING",
            confidence=_confidence(0.7, inputs, uses_labels=False),
            summary="Drift detected but labels are missing or too thin to tell whether the model got worse — collect labels and investigate.",
            evidence=_drift_evidence(inputs)
            + ["Drift alone does not prove accuracy loss; ground-truth labels are required."],
            why_not=_why_not_retrain(inputs),
            secondary_actions=["INVESTIGATE"],
            rule_id="R9_drift_no_labels",
        )

    # R10: drift present, performance measured and OK.
    if any_signal:
        return Recommendation(
            action="MONITOR",
            severity="WATCH",
            confidence=_confidence(0.7, inputs, uses_labels=True),
            summary="Drift detected but measured performance is unchanged — monitor; drift is not degradation.",
            evidence=_drift_evidence(inputs),
            why_not=_why_not_retrain(inputs),
            rule_id="R10_drift_perf_ok",
        )

    # R11: nothing to act on.
    return Recommendation(
        action="NO_ACTION",
        severity="OK",
        confidence=_confidence(0.85, inputs, uses_labels=True),
        summary="No drift, no quality issues, and no measured degradation — no action needed.",
        evidence=_drift_evidence(inputs) or ["All monitored signals are within normal ranges."],
        why_not=[],
        rule_id="R11_no_action",
    )
