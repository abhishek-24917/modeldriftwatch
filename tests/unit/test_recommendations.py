"""Every row of the recommendation decision table ."""

from modeldriftwatch.app.services.recommend.rules import RecommendationInputs, evaluate


def _base(**kw) -> RecommendationInputs:  # type: ignore[no-untyped-def]
    defaults: dict = {
        "dataset_drift": False,
        "drifted_feature_share": 0.0,
        "importance_weighted_share": 0.0,
        "drifted_features": (),
        "prediction_drift": False,
        "batch_rows": 2000,
        "label_coverage": 1.0,
        "n_labeled": 2000,
        "performance_status": "no_significant_change",
    }
    defaults.update(kw)
    return RecommendationInputs(**defaults)


DRIFTED = ({"feature": "temperature", "psi": 0.41, "severity": "high", "importance_weight": 0.6},)


def test_no_action_when_all_quiet() -> None:
    rec = evaluate(_base())
    assert rec.action == "NO_ACTION" and rec.severity == "OK" and rec.rule_id == "R11_no_action"


def test_minor_low_importance_drift_monitors() -> None:
    rec = evaluate(
        _base(
            dataset_drift=False,
            drifted_feature_share=0.5,
            importance_weighted_share=0.1,
            drifted_features=(
                {"feature": "x", "psi": 0.15, "severity": "moderate", "importance_weight": 0.05},
            ),
        )
    )
    assert rec.action == "MONITOR"
    assert any("not significantly degraded" in w for w in rec.why_not)


def test_drift_without_labels_collects_labels() -> None:
    rec = evaluate(
        _base(
            dataset_drift=True,
            drifted_feature_share=1.0,
            importance_weighted_share=0.9,
            drifted_features=DRIFTED,
            prediction_drift=True,
            performance_status="unavailable",
            label_coverage=0.0,
            n_labeled=0,
        )
    )
    assert rec.action == "COLLECT_LABELS"
    assert rec.secondary_actions == ["INVESTIGATE"]
    assert any("temperature" in e for e in rec.evidence)
    assert any("drift alone" in w.lower() or "not degradation" in w.lower() for w in rec.why_not)


def test_quality_critical_investigates_before_retrain() -> None:
    rec = evaluate(
        _base(
            dataset_drift=True,
            drifted_features=DRIFTED,
            performance_status="degraded",
            quality_findings=(
                {
                    "check": "schema_missing_columns",
                    "severity": "critical",
                    "message": "missing col",
                },
            ),
        )
    )
    assert rec.action == "INVESTIGATE" and rec.severity == "CRITICAL"


def test_quality_warning_investigates_pipeline() -> None:
    rec = evaluate(
        _base(
            quality_findings=(
                {"check": "missing_rate_change", "severity": "warning", "message": "missing spike"},
            ),
        )
    )
    assert rec.action == "INVESTIGATE" and rec.rule_id == "R6_quality_break"


def test_degraded_without_drift_investigates_concept() -> None:
    rec = evaluate(_base(performance_status="degraded"))
    assert rec.action == "INVESTIGATE"
    assert "concept drift" in rec.summary.lower()


def test_drift_and_degraded_retrains() -> None:
    rec = evaluate(
        _base(
            dataset_drift=True,
            drifted_feature_share=1.0,
            importance_weighted_share=0.9,
            drifted_features=DRIFTED,
            performance_status="degraded",
            performance_evidence=(
                "rmse changed by 1.2 (95% CI [0.8, 1.6]) on 1000 labeled rows, label coverage 50%.",
            ),
        )
    )
    assert rec.action == "RETRAIN" and rec.severity == "CRITICAL"
    assert any(e.startswith("rmse changed") for e in rec.evidence)


def _degraded_drift_base(**kw) -> RecommendationInputs:  # type: ignore[no-untyped-def]
    defaults: dict = {
        "dataset_drift": True,
        "drifted_feature_share": 1.0,
        "importance_weighted_share": 0.9,
        "drifted_features": DRIFTED,
        "performance_status": "degraded",
    }
    defaults.update(kw)
    return _base(**defaults)


def test_r4b_unvalidated_when_no_challenger_evaluated() -> None:
    rec = evaluate(_degraded_drift_base())
    assert rec.action == "RETRAIN" and rec.rule_id == "R4b_drift_degraded_unvalidated"
    assert any(
        "R4b (unvalidated)" in e and "no challenger has been evaluated" in e for e in rec.evidence
    )
    assert "run a challenger" in rec.summary.lower()


def test_r4b_unvalidated_when_challenger_evaluated_but_not_beaten() -> None:
    rec = evaluate(_degraded_drift_base(challenger_evaluated=True))
    assert rec.action == "RETRAIN" and rec.rule_id == "R4b_drift_degraded_unvalidated"
    assert any("did not beat" in e for e in rec.evidence)
    assert "validate a new model before promotion" in rec.summary.lower()


def test_r4a_validated_when_challenger_beats_and_degraded() -> None:
    rec = evaluate(
        _degraded_drift_base(
            challenger_beats=(
                {"type": "lgbm", "vs_champion_delta": 2.1, "primary_metric": "rmse"},
            ),
            challenger_evaluated=True,
        )
    )
    assert rec.action == "RETRAIN" and rec.rule_id == "R4a_drift_degraded_challenger_validated"
    assert rec.severity == "CRITICAL"  # high-severity drift keeps R4 severity, not R2's WARNING
    assert any("R4a (validated)" in e for e in rec.evidence)


def test_challenger_beats_retrains_even_without_drift() -> None:
    rec = evaluate(
        _base(
            challenger_beats=({"type": "lgbm", "vs_champion_delta": 2.1, "primary_metric": "rmse"},)
        )
    )
    assert rec.action == "RETRAIN"
    assert "lgbm" in rec.summary


def test_drift_with_ok_performance_monitors_not_retrains() -> None:
    rec = evaluate(
        _base(
            dataset_drift=True,
            drifted_feature_share=1.0,
            importance_weighted_share=0.9,
            drifted_features=DRIFTED,
            performance_status="no_significant_change",
        )
    )
    assert rec.action == "MONITOR"
    assert any("Not recommending RETRAIN" in w for w in rec.why_not)


def test_low_confidence_never_escalates() -> None:
    rec = evaluate(
        _base(
            low_confidence=True,
            dataset_drift=True,
            drifted_features=DRIFTED,
            performance_status="degraded",
            batch_rows=40,
        )
    )
    assert rec.action == "MONITOR" and rec.severity == "WATCH"


def test_error_stream_hint_investigates() -> None:
    rec = evaluate(_base(error_stream_events=3, performance_status="no_significant_change"))
    assert rec.action == "INVESTIGATE" and rec.rule_id == "R7_error_stream_hint"


def test_confidence_bounds() -> None:
    for inputs in (
        _base(),
        _base(dataset_drift=True, drifted_features=DRIFTED, performance_status="degraded"),
        _base(low_confidence=True),
    ):
        rec = evaluate(inputs)
        assert 0.0 < rec.confidence <= 0.98
