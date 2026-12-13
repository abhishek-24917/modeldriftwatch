"""ADWIN/error-stream monitors + simulator scenarios ."""

import asyncio

import numpy as np
import pandas as pd
import pytest
from modeldriftwatch.app.services.streaming.adwin_monitor import (
    ErrorStreamMonitor,
    FeatureADWINMonitor,
    StreamProcessor,
)
from modeldriftwatch.app.services.streaming.manager import StreamManager
from modeldriftwatch.app.services.streaming.simulator import generate_scenario


def test_adwin_sudden_shift_bounded_delay() -> None:
    rng = np.random.default_rng(0)
    monitor = FeatureADWINMonitor(["x"], delta=0.002)
    events = []
    for i in range(1500):
        value = rng.normal(0, 1) if i < 500 else rng.normal(3, 1)
        events.extend(monitor.update_row({"x": float(value)}, i))
    assert events, "expected an ADWIN detection"
    first = events[0]
    assert first.feature == "x" and first.detector == "adwin"
    assert 500 <= first.index <= 700  # bounded detection delay


def test_adwin_stationary_no_false_alarm() -> None:
    rng = np.random.default_rng(0)
    monitor = FeatureADWINMonitor(["x"], delta=0.002)
    events = []
    for i in range(2000):
        events.extend(monitor.update_row({"x": float(rng.normal(0, 1))}, i))
    assert events == []


def test_error_monitor_regression_concept_shift() -> None:
    rng = np.random.default_rng(0)
    monitor = ErrorStreamMonitor(task_type="regression", delta=0.002)
    events = []
    for i in range(2000):
        y = rng.normal(0, 1)
        pred = y + rng.normal(0, 0.2) if i < 1000 else y + rng.normal(0, 3)
        events.extend(monitor.update(float(pred), float(y), i))
    assert any(e.feature == "__error__" and e.detector == "adwin_error" for e in events)
    assert all(e.index >= 1000 for e in events)


def test_error_monitor_binary_ddm() -> None:
    rng = np.random.default_rng(0)
    monitor = ErrorStreamMonitor(task_type="binary", delta=0.002)
    events = []
    for i in range(3000):
        label = 0 if i < 1000 else int(rng.random() < 0.5)
        events.extend(monitor.update(0, label, i))
    detectors = {e.detector for e in events}
    assert "ddm" in detectors
    assert min(e.index for e in events) >= 1000


def _run_processor(frame: pd.DataFrame):
    processor = StreamProcessor(
        feature_monitor=FeatureADWINMonitor(["temperature"], delta=0.002),
        error_monitor=ErrorStreamMonitor(task_type="regression", delta=0.002),
        prediction_column="prediction",
        target_column="consumption",
    )
    events = []
    for i, row in enumerate(frame.to_dict("records")):
        events.extend(processor.process_row(row, i))
    return events


def test_simulator_covariate_without_perf_loss() -> None:
    sim = generate_scenario("covariate_no_perf_loss", seed=42, n_rows=2000)
    frame = sim.frame
    mid = 1000
    assert frame["temperature"].iloc[mid:].mean() - frame["temperature"].iloc[:mid].mean() > 5
    err_before = (frame["prediction"].iloc[:mid] - frame["consumption"].iloc[:mid]).abs().mean()
    err_after = (frame["prediction"].iloc[mid:] - frame["consumption"].iloc[mid:]).abs().mean()
    assert err_after < err_before * 1.5  # drift without degradation
    events = _run_processor(frame)
    assert any(e.feature == "temperature" for e in events)
    assert not any(e.feature == "__error__" for e in events)


def test_simulator_concept_drift_without_input_drift() -> None:
    sim = generate_scenario("concept_no_input_drift", seed=42, n_rows=2000)
    frame = sim.frame
    mid = 1000
    assert (
        abs(frame["temperature"].iloc[mid:].mean() - frame["temperature"].iloc[:mid].mean()) < 1.0
    )
    err_before = (frame["prediction"].iloc[:mid] - frame["consumption"].iloc[:mid]).abs().mean()
    err_after = (frame["prediction"].iloc[mid:] - frame["consumption"].iloc[mid:]).abs().mean()
    assert err_after > err_before * 2  # degradation without input drift
    events = _run_processor(frame)
    assert any(e.feature == "__error__" for e in events)
    assert not any(e.feature == "temperature" for e in events)


def test_stream_manager_runs_to_completion() -> None:
    sim = generate_scenario("sudden_covariate", seed=7, n_rows=600)
    processor = StreamProcessor(
        feature_monitor=FeatureADWINMonitor(["temperature"], delta=0.002),
        error_monitor=None,
    )
    collected: list = []
    manager = StreamManager(
        processor, sim.frame, on_event=lambda e, row: collected.append(e), injections=sim.injections
    )

    async def drive() -> None:
        manager.start()
        for _ in range(200):
            if manager.status == "completed":
                break
            await asyncio.sleep(0.01)

    asyncio.run(drive())
    assert manager.status == "completed"
    assert manager.events and collected == manager.events
    snap = manager.snapshot()
    assert snap["n_rows"] == 600 and snap["n_events"] >= 1
    assert snap["injections"] == sim.injections


def test_simulator_unknown_scenario_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        generate_scenario("nope", seed=1, n_rows=500)


@pytest.mark.parametrize(
    "scenario",
    [
        "stationary",
        "sudden_covariate",
        "gradual_covariate",
        "outlier_burst",
        "quality_unit_change",
        "missing_spike",
    ],
)
def test_all_scenarios_generate(scenario: str) -> None:
    sim = generate_scenario(scenario, seed=11, n_rows=400)
    assert sim.frame.shape[0] == 400
    assert {"timestamp", "temperature", "hour", "dow", "consumption", "prediction"} <= set(
        sim.frame.columns
    )
    if scenario == "stationary":
        assert sim.injections == []
    else:
        assert sim.injections and sim.injections[0]["index"] == 200
    if scenario == "missing_spike":
        assert sim.frame["temperature"].isna().sum() > 0


def test_monitors_skip_unusable_values() -> None:
    monitor = FeatureADWINMonitor(["x"], delta=0.002)
    assert monitor.update_row({"x": None}, 0) == []
    assert monitor.update_row({"x": float("nan")}, 1) == []
    assert monitor.update_row({"x": "not-a-number"}, 2) == []
    assert monitor.update_row({}, 3) == []
    errors = ErrorStreamMonitor(task_type="regression")
    assert errors.update(None, 1.0, 0) == []
    assert errors.update(1.0, None, 1) == []
    assert errors.update("bad", 1.0, 2) == []


def test_ingestion_memory_bounded_after_1m_rows() -> None:
    """Retention ring buffer + bounded queue: after 1M pushed rows the
    in-memory retained set stays at the configured cap while the processed
    counter reflects every row. Empty-feature processor keeps this fast;
    queue/retention accounting is what is under test."""
    import pandas as pd

    processor = StreamProcessor(feature_monitor=FeatureADWINMonitor([]), error_monitor=None)
    manager = StreamManager(
        processor,
        pd.DataFrame(columns=["x"]),
        source="ingestion",
        row_queue_maxsize=1_000,
        max_retained_rows=1_000,
    )

    async def drive() -> None:
        manager.start()
        pushed = 0
        while pushed < 1_000_000:
            chunk = [{"x": 1.0}] * 1_000
            try:
                await manager.push_rows(chunk)
                pushed += len(chunk)
            except asyncio.QueueFull:
                await asyncio.sleep(0)
        for _ in range(1200):
            if manager.snapshot()["n_rows"] >= 1_000_000:
                break
            await asyncio.sleep(0.05)
        await manager.stop()

    asyncio.run(drive())
    snap = manager.snapshot()
    assert snap["n_rows"] == 1_000_000
    assert len(manager._records) == 1_000  # ring buffer at cap, not 1M
    assert manager.retained_start_index == 1_000_000 - 1_000
    assert len(manager.record_frame()) == 1_000


def test_series_cache_ttl() -> None:
    from modeldriftwatch.app.api.stream import (
        _SERIES_CACHE,
        _series_cache_get,
        _series_cache_put,
    )

    _SERIES_CACHE.clear()
    payload: dict = {"indices": [0, 1, 2]}
    _series_cache_put(99, payload, now=100.0)
    assert _series_cache_get(99, now=100.5) is payload
    assert _series_cache_get(99, now=101.1) is None  # past the ~1s TTL
    assert _series_cache_get(12345, now=100.5) is None
    _SERIES_CACHE.clear()


def test_manager_pause_resume_stop() -> None:
    sim = generate_scenario("sudden_covariate", seed=5, n_rows=200)
    processor = StreamProcessor(
        feature_monitor=FeatureADWINMonitor(["temperature"], delta=0.002), error_monitor=None
    )
    manager = StreamManager(processor, sim.frame, rows_per_second=20000)

    async def drive() -> None:
        manager.start()
        await asyncio.sleep(0.02)
        manager.pause()
        assert manager.status == "paused"
        manager.resume()
        manager._pause_gate.set()
        for _ in range(1500):
            if manager.status == "completed":
                break
            await asyncio.sleep(0.01)
        assert manager.status == "completed"

    asyncio.run(drive())

    # stop() on a long-running stream
    sim2 = generate_scenario("stationary", seed=5, n_rows=2000)
    manager2 = StreamManager(
        StreamProcessor(FeatureADWINMonitor(["temperature"]), None),
        sim2.frame,
        rows_per_second=50,
    )

    async def drive_stop() -> None:
        manager2.start()
        await asyncio.sleep(0.05)
        await manager2.stop()
        assert manager2.status == "stopped"

    asyncio.run(drive_stop())
