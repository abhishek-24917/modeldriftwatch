"""Streaming API: synchronous simulation, async stream + SSE, persisted events ."""

import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Base
from modeldriftwatch.app.main import create_app


@pytest.fixture()
def client(tmp_path) -> Iterator[TestClient]:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'stream.db'}",
        storage_dir=tmp_path / "storage",
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        yield c
    app.state.engine.dispose()


def _project(client: TestClient, name: str = "stream-project") -> int:
    resp = client.post("/api/v1/projects", json={"name": name, "task_type": "regression"})
    assert resp.status_code == 201, resp.text
    return int(resp.json()["id"])


def test_simulate_sudden_covariate(client: TestClient) -> None:
    pid = _project(client)
    resp = client.post(
        f"/api/v1/projects/{pid}/simulate",
        json={"scenario": "sudden_covariate", "seed": 42, "n_rows": 1200},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["injections"] and body["injections"][0]["index"] == 600
    temp_events = [e for e in body["events"] if e["feature"] == "temperature"]
    assert temp_events, body["events"][:3]
    assert 600 <= temp_events[0]["index"] <= 850

    history = client.get(f"/api/v1/projects/{pid}/stream/events/history").json()
    assert len(history) >= 1
    assert history[0]["detector"] == "adwin"


def test_simulate_concept_drift_without_input_drift(client: TestClient) -> None:
    pid = _project(client, name="concept-project")
    resp = client.post(
        f"/api/v1/projects/{pid}/simulate",
        json={"scenario": "concept_no_input_drift", "seed": 42, "n_rows": 2000},
    )
    assert resp.status_code == 200, resp.text
    events = resp.json()["events"]
    assert any(e["feature"] == "__error__" for e in events)
    assert not any(e["feature"] == "temperature" for e in events)


def test_simulate_unknown_scenario_422(client: TestClient) -> None:
    pid = _project(client, name="bad-scenario-project")
    resp = client.post(f"/api/v1/projects/{pid}/simulate", json={"scenario": "nope", "n_rows": 500})
    assert resp.status_code == 422


def test_stream_start_refused_when_multiworker_detected(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # stream state is per-process; refuse starts under detected
    # multi-worker deployments instead of silently diverging.
    monkeypatch.setenv("WEB_CONCURRENCY", "4")
    pid = _project(client, name="multiworker-project")
    resp = client.post(
        f"/api/v1/projects/{pid}/stream/start",
        json={"scenario": "stationary", "seed": 1, "n_rows": 100},
    )
    assert resp.status_code == 503, resp.text
    assert "single-worker" in resp.json()["error"]["message"]


def test_async_stream_status_and_sse(client: TestClient) -> None:
    pid = _project(client, name="async-project")
    resp = client.post(
        f"/api/v1/projects/{pid}/stream/start",
        json={"scenario": "sudden_covariate", "seed": 3, "n_rows": 800},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["status"] == "running"

    deadline = time.time() + 15
    status = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/projects/{pid}/stream/status").json()
        if status["status"] == "completed":
            break
        time.sleep(0.2)
    assert status["status"] == "completed", status
    assert status["n_events"] >= 1

    sse = client.get(f"/api/v1/projects/{pid}/stream/events")
    assert sse.status_code == 200, sse.text
    assert "text/event-stream" in sse.headers["content-type"]
    assert "event: stream_event" in sse.text
    assert "event: done" in sse.text

    history = client.get(f"/api/v1/projects/{pid}/stream/events/history").json()
    assert len(history) >= 1

    series = client.get(f"/api/v1/projects/{pid}/stream/series")
    assert series.status_code == 200, series.text
    body = series.json()
    assert "temperature" in body["series"]
    assert body["events"] and body["injections"]


def test_stream_pause_resume_stop(client: TestClient) -> None:
    pid = _project(client, name="lifecycle-project")
    started = client.post(
        f"/api/v1/projects/{pid}/stream/start",
        json={"scenario": "stationary", "seed": 1, "n_rows": 2000, "rows_per_second": 50},
    )
    assert started.status_code == 201, started.text
    try:
        paused = client.post(f"/api/v1/projects/{pid}/stream/pause")
        assert paused.status_code == 200, paused.text
        assert paused.json()["status"] == "paused"

        resumed = client.post(f"/api/v1/projects/{pid}/stream/resume")
        assert resumed.status_code == 200, resumed.text

        conflict = client.post(
            f"/api/v1/projects/{pid}/stream/start",
            json={"scenario": "stationary", "seed": 1, "n_rows": 500},
        )
        assert conflict.status_code == 409
    finally:
        stopped = client.post(f"/api/v1/projects/{pid}/stream/stop")
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopped"

    status = client.get(f"/api/v1/projects/{pid}/stream/status").json()
    assert status["status"] == "stopped"


def test_demo_simulation_rate_limited_without_key(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    _DEMO_HITS.clear()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'demo.db'}",
        storage_dir=tmp_path / "storage",
        api_key="demo-test-key",
        auth_disabled=False,
        demo_simulation=True,
        demo_simulation_rate_limit_per_hour=2,
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "demo-test-key"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 200}
        # Anonymous demo simulation: allowed up to the rate limit, then 429.
        assert c.post(f"/api/v1/projects/{pid}/simulate", json=payload).status_code == 200
        assert c.post(f"/api/v1/projects/{pid}/simulate", json=payload).status_code == 200
        limited = c.post(f"/api/v1/projects/{pid}/simulate", json=payload)
        assert limited.status_code == 429
        # A valid key bypasses the demo limiter entirely.
        keyed = c.post(
            f"/api/v1/projects/{pid}/simulate",
            json=payload,
            headers={"X-API-Key": "demo-test-key"},
        )
        assert keyed.status_code == 200
        # Non-simulator writes still require the key.
        denied = c.post(f"/api/v1/projects/{pid}/batches", json={})
        assert denied.status_code == 401
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def test_demo_simulation_xff_keying_row_cap_and_project_gate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    _DEMO_HITS.clear()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'demo2.db'}",
        storage_dir=tmp_path / "storage",
        api_key="k",
        auth_disabled=False,
        demo_simulation=True,
        demo_simulation_rate_limit_per_hour=1,
        forwarded_trusted_proxy_count=1,
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        demo_pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        other_pid = c.post(
            "/api/v1/projects",
            json={"name": "someone-elses", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 100}
        # Anonymous on non-demo project: 401 even though demo mode is on.
        assert c.post(f"/api/v1/projects/{other_pid}/simulate", json=payload).status_code == 401
        # Row cap for anonymous callers (own XFF bucket so quota doesn't mask the 422).
        big = {**payload, "n_rows": 20_001}
        capped = c.post(
            f"/api/v1/projects/{demo_pid}/simulate",
            json=big,
            headers={"X-Forwarded-For": "203.0.113.55"},
        )
        assert capped.status_code == 422
        # XFF keying: same forwarded IP exhausts its bucket, a different one passes.
        h1 = {"X-Forwarded-For": "203.0.113.10"}
        assert (
            c.post(f"/api/v1/projects/{demo_pid}/simulate", json=payload, headers=h1).status_code
            == 200
        )
        assert (
            c.post(f"/api/v1/projects/{demo_pid}/simulate", json=payload, headers=h1).status_code
            == 429
        )
        h2 = {"X-Forwarded-For": "203.0.113.99"}
        assert (
            c.post(f"/api/v1/projects/{demo_pid}/simulate", json=payload, headers=h2).status_code
            == 200
        )
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def _reference(client: TestClient, pid: int, headers: dict | None = None) -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "temperature": [20.0 + (i % 5) for i in range(200)],
            "prediction": [10.0] * 200,
            "target": [10.0] * 200,
            "grp": ["a"] * 200,
        }
    )
    resp = client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("ref.csv", frame.to_csv(index=False).encode(), "text/csv")},
        headers=headers,
    )
    assert resp.status_code == 201, resp.text


def test_ingestion_stream_push_rows_produces_events(client: TestClient) -> None:
    pid = _project(client, name="ingest-project")
    _reference(client, pid)
    started = client.post(f"/api/v1/projects/{pid}/stream/start", json={"source": "ingestion"})
    assert started.status_code == 201, started.text
    assert started.json()["source"] == "ingestion"
    assert started.json()["status"] == "running"
    try:
        rows = [
            {"temperature": 20.0, "prediction": 10.0, "target": 10.0, "grp": "a"}
            for _ in range(300)
        ] + [
            {"temperature": 35.0, "prediction": 10.0, "target": 10.0, "grp": "a"}
            for _ in range(300)
        ]
        pushed = client.post(f"/api/v1/projects/{pid}/stream/rows", json={"rows": rows})
        assert pushed.status_code == 202, pushed.text
        assert pushed.json()["accepted"] == 600

        deadline = time.time() + 15
        status = {}
        while time.time() < deadline:
            status = client.get(f"/api/v1/projects/{pid}/stream/status").json()
            if status["n_rows"] == 600 and status["n_events"] >= 1:
                break
            time.sleep(0.2)
        assert status["n_rows"] == 600, status
        assert status["n_events"] >= 1, status

        history = client.get(f"/api/v1/projects/{pid}/stream/events/history").json()
        assert any(e["feature"] == "temperature" for e in history), history[:3]

        # Columnar shape is accepted too.
        col_pushed = client.post(
            f"/api/v1/projects/{pid}/stream/rows",
            json={"columns": {"temperature": [35.0] * 10, "grp": ["a"] * 10}},
        )
        assert col_pushed.status_code == 202, col_pushed.text

        # Unknown columns are rejected against the feature schema.
        bad = client.post(
            f"/api/v1/projects/{pid}/stream/rows",
            json={"rows": [{"temperature": 1.0, "nope": 2}]},
        )
        assert bad.status_code == 422, bad.text
        assert "nope" in bad.text
    finally:
        client.post(f"/api/v1/projects/{pid}/stream/stop")

    # Pushing after stop is a clear conflict, not a silent drop.
    after_stop = client.post(
        f"/api/v1/projects/{pid}/stream/rows", json={"rows": [{"temperature": 1.0}]}
    )
    assert after_stop.status_code == 409, after_stop.text


def test_ingestion_queue_full_returns_429_with_retry_after(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    _DEMO_HITS.clear()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'qfull.db'}",
        storage_dir=tmp_path / "storage",
        api_key="k",
        auth_disabled=False,
        stream_row_queue_maxsize=5,
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    key = {"X-API-Key": "k"}
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "qfull-project", "task_type": "regression"},
            headers=key,
        ).json()["id"]
        _reference(c, pid, headers=key)
        started = c.post(
            f"/api/v1/projects/{pid}/stream/start",
            json={"source": "ingestion"},
            headers=key,
        )
        assert started.status_code == 201, started.text
        try:
            assert c.post(f"/api/v1/projects/{pid}/stream/pause", headers=key).status_code == 200
            # One push larger than the whole bounded queue fails atomically.
            rows = [{"temperature": 20.0, "prediction": 10.0, "target": 10.0, "grp": "a"}] * 6
            resp = c.post(f"/api/v1/projects/{pid}/stream/rows", json={"rows": rows}, headers=key)
            assert resp.status_code == 429, resp.text
            assert resp.headers.get("retry-after") == "1"
            # A push within capacity is accepted while paused (queued).
            ok = c.post(
                f"/api/v1/projects/{pid}/stream/rows",
                json={"rows": rows[:5]},
                headers=key,
            )
            assert ok.status_code == 202, ok.text
        finally:
            c.post(f"/api/v1/projects/{pid}/stream/resume", headers=key)
            c.post(f"/api/v1/projects/{pid}/stream/stop", headers=key)
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def test_push_rows_without_ingestion_stream_409(client: TestClient) -> None:
    pid = _project(client, name="no-stream-project")
    _reference(client, pid)
    resp = client.post(f"/api/v1/projects/{pid}/stream/rows", json={"rows": [{"temperature": 1.0}]})
    assert resp.status_code == 409, resp.text


def test_ingestion_start_without_schema_422(client: TestClient) -> None:
    pid = _project(client, name="no-schema-project")
    resp = client.post(f"/api/v1/projects/{pid}/stream/start", json={"source": "ingestion"})
    assert resp.status_code == 422, resp.text
    assert "feature schema" in resp.text


def test_demo_rate_limit_forged_leftmost_xff_keeps_same_bucket(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Trusted-proxy count=1: the real client is the rightmost XFF entry
    (appended by the trusted proxy); a forged leftmost entry must not mint
    a fresh rate-limit bucket."""
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    _DEMO_HITS.clear()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'xff.db'}",
        storage_dir=tmp_path / "storage",
        api_key="k",
        auth_disabled=False,
        demo_simulation=True,
        demo_simulation_rate_limit_per_hour=1,
        forwarded_trusted_proxy_count=1,
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 100}
        # Forged leftmost, real (rightmost) client 203.0.113.10.
        first = {"X-Forwarded-For": "9.9.9.9, 203.0.113.10"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=first).status_code
            == 200
        )
        # Different forged leftmost, same real client: same bucket -> 429.
        second = {"X-Forwarded-For": "8.8.8.8, 203.0.113.10"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=second).status_code
            == 429
        )
        # Different real client (rightmost): fresh bucket -> 200.
        third = {"X-Forwarded-For": "8.8.8.8, 203.0.113.11"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=third).status_code
            == 200
        )
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def _demo_client(tmp_path, db_name: str, **overrides):  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    _DEMO_HITS.clear()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / db_name}",
        storage_dir=tmp_path / "storage",
        api_key="k",
        auth_disabled=False,
        demo_simulation=True,
        demo_simulation_rate_limit_per_hour=1,
        forwarded_trusted_proxy_count=1,
        allow_model_upload=False,
        **overrides,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    return app


def test_demo_rate_limit_ipv6_buckets_by_64(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """IPv6 privacy addresses in one /64 share a bucket; another /64 is fresh."""
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    app = _demo_client(tmp_path, "ip6.db")
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 100}
        h1 = {"X-Forwarded-For": "2001:db8:1:2::1"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h1).status_code == 200
        )
        h2 = {"X-Forwarded-For": "2001:db8:1:2::99"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h2).status_code == 429
        )
        h3 = {"X-Forwarded-For": "2001:db8:1:3::1"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h3).status_code == 200
        )
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def test_demo_rate_limit_configured_header_takes_precedence(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """DRIFTWATCH_CLIENT_IP_HEADER wins over X-Forwarded-For entirely."""
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    app = _demo_client(tmp_path, "hdr.db", client_ip_header="True-Client-IP")
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 100}
        h1 = {"X-Forwarded-For": "9.9.9.9", "True-Client-IP": "203.0.113.20"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h1).status_code == 200
        )
        # Different XFF, same trusted header value: same bucket -> 429.
        h2 = {"X-Forwarded-For": "8.8.8.8", "True-Client-IP": "203.0.113.20"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h2).status_code == 429
        )
        # Same XFF as h1, different trusted header value: fresh bucket -> 200.
        h3 = {"X-Forwarded-For": "9.9.9.9", "True-Client-IP": "203.0.113.21"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h3).status_code == 200
        )
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def test_demo_rate_limit_invalid_configured_header_falls_back_to_xff(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A configured client-IP header whose value is not a valid IP is
    ignored; derivation falls back to XFF (then peer)."""
    from modeldriftwatch.app.api.stream import _DEMO_HITS

    app = _demo_client(tmp_path, "badhdr.db", client_ip_header="True-Client-IP")
    with TestClient(app) as c:
        pid = c.post(
            "/api/v1/projects",
            json={"name": "demo-electricity", "task_type": "regression"},
            headers={"X-API-Key": "k"},
        ).json()["id"]
        payload = {"scenario": "stationary", "seed": 1, "n_rows": 100}
        h1 = {"X-Forwarded-For": "203.0.113.30", "True-Client-IP": "not-an-ip"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h1).status_code == 200
        )
        # Different invalid header value, same XFF client: if the invalid
        # header were used as the bucket key this would be a fresh bucket;
        # falling back to XFF keeps the same bucket -> 429.
        h2 = {"X-Forwarded-For": "203.0.113.30", "True-Client-IP": "also-invalid"}
        assert (
            c.post(f"/api/v1/projects/{pid}/simulate", json=payload, headers=h2).status_code == 429
        )
    app.state.engine.dispose()
    _DEMO_HITS.clear()


def test_series_cache_cleared_on_stream_restart(client: TestClient) -> None:
    """Stopping/starting a stream drops its cached /stream/series payload:
    the new stream's first series response must not be the old stream's."""
    pid = _project(client, name="series-restart-project")
    started = client.post(
        f"/api/v1/projects/{pid}/stream/start",
        json={"scenario": "stationary", "seed": 1, "n_rows": 2000},
    )
    assert started.status_code == 201, started.text
    deadline = time.time() + 15
    while time.time() < deadline:
        if client.get(f"/api/v1/projects/{pid}/stream/status").json()["status"] == "completed":
            break
        time.sleep(0.2)
    first = client.get(f"/api/v1/projects/{pid}/stream/series").json()
    assert max(first["indices"]) > 1000, first["indices"][:3]

    stopped = client.post(f"/api/v1/projects/{pid}/stream/stop")
    assert stopped.status_code == 200, stopped.text
    restarted = client.post(
        f"/api/v1/projects/{pid}/stream/start",
        json={"scenario": "stationary", "seed": 2, "n_rows": 200},
    )
    assert restarted.status_code == 201, restarted.text
    try:
        # Immediately (well within the 1s TTL): must reflect the new,
        # 200-row stream, not the cached 2000-row payload.
        second = client.get(f"/api/v1/projects/{pid}/stream/series").json()
        assert second["indices"], second
        assert max(second["indices"]) < 200, second["indices"][:3]
    finally:
        client.post(f"/api/v1/projects/{pid}/stream/stop")


def test_demo_rate_limiter_flood_cannot_evict_live_bucket() -> None:
    """At the 10k-key cap, fresh keys fail closed instead of evicting a
    legitimate caller's live bucket (which would reset its quota)."""
    import time

    from modeldriftwatch.app.api import stream as stream_mod

    stream_mod._DEMO_HITS.clear()
    now = time.time()
    legit = "simulation:legit"
    assert stream_mod._demo_rate_ok(legit, 2) is True
    for i in range(stream_mod._DEMO_MAX_KEYS - 1):
        stream_mod._DEMO_HITS[f"simulation:flood-{i}"] = [now]
    # Table full of live keys: a brand-new key is rejected, nothing evicted.
    assert stream_mod._demo_rate_ok("simulation:brand-new", 2) is False
    assert "simulation:brand-new" not in stream_mod._DEMO_HITS
    assert legit in stream_mod._DEMO_HITS
    # The legitimate bucket kept its count: second hit passes, third is denied.
    assert stream_mod._demo_rate_ok(legit, 2) is True
    assert stream_mod._demo_rate_ok(legit, 2) is False
    stream_mod._DEMO_HITS.clear()


def test_demo_rate_limiter_evicts_stale_keys() -> None:
    import time

    from modeldriftwatch.app.api import stream as stream_mod

    stream_mod._DEMO_HITS.clear()
    stream_mod._DEMO_HITS["simulation:stale"] = [time.time() - 7200]
    assert stream_mod._demo_rate_ok("simulation:fresh", 5) is True
    assert "simulation:stale" not in stream_mod._DEMO_HITS
    stream_mod._DEMO_HITS.clear()
