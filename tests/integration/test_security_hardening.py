"""Security hardening: headers, path traversal, upload caps."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Base
from modeldriftwatch.app.main import create_app


@pytest.fixture()
def env(tmp_path) -> Iterator[dict]:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'sec.db'}",
        storage_dir=tmp_path / "storage",
        allow_model_upload=False,
        max_upload_mb=1,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        yield {"client": c, "tmp": tmp_path}
    app.state.engine.dispose()


def test_security_headers(env) -> None:  # type: ignore[no-untyped-def]
    client: TestClient = env["client"]
    resp = client.get("/health")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert resp.headers["X-Request-ID"]


def test_traversal_filename_stays_in_storage(env) -> None:  # type: ignore[no-untyped-def]
    client: TestClient = env["client"]
    pid = client.post("/api/v1/projects", json={"name": "sec-project"}).json()["id"]
    frame = pd.DataFrame({"temperature": [1.0, 2.0, 3.0], "prediction": [0.5, 0.6, 0.7]})
    resp = client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("../../evil.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    storage = Path(env["tmp"]) / "storage"
    files = [p for p in storage.rglob("*") if p.is_file()]
    assert files and all(str(p).startswith(str(storage)) for p in files)
    assert not (Path(env["tmp"]) / "evil.csv").exists()


def test_oversize_upload_rejected(env) -> None:  # type: ignore[no-untyped-def]
    client: TestClient = env["client"]
    pid = client.post("/api/v1/projects", json={"name": "big-project"}).json()["id"]
    big_csv = ("x," * 100 + "\n" + "1," * 100 + "\n") * 20000  # >1MB
    resp = client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("big.csv", big_csv.encode(), "text/csv")},
    )
    # ASGI body limit (max_upload 1MB + 5MB overhead) fires before parsing;
    # slightly smaller bodies still hit the ingestion cap (422) — both reject.
    assert resp.status_code in (413, 422)
    assert (
        "exceeds" in resp.json()["error"]["message"]
        or "byte limit" in resp.json()["error"]["message"]
    )


def test_security_headers_on_500_responses() -> None:
    # Pure-ASGI middleware must add headers even on the 500 error envelope.
    from modeldriftwatch.app.main import RequestIdMiddleware
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def boom(request) -> JSONResponse:  # type: ignore[no-untyped-def]
        raise RuntimeError("synthetic failure")

    async def _unhandled(request, exc) -> JSONResponse:  # type: ignore[no-untyped-def]
        return JSONResponse(
            {"error": {"code": "internal_error", "message": "Internal server error."}},
            status_code=500,
        )

    starlette_app = Starlette(
        routes=[Route("/boom-test", boom)],
        exception_handlers={Exception: _unhandled},
    )

    with TestClient(RequestIdMiddleware(starlette_app), raise_server_exceptions=False) as c:
        resp = c.get("/boom-test")
    assert resp.status_code == 500
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["X-Request-ID"]


def test_startup_sweeps_stale_background_batches(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.db.models import Batch, Project

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'stale.db'}",
        storage_dir=tmp_path / "storage",
        auth_disabled=True,
    )
    app = create_app(settings)
    engine = app.state.engine
    Base.metadata.create_all(engine)
    factory = app.state.session_factory
    session = factory()
    project = Project(name="stale-proj", task_type="regression")
    session.add(project)
    session.flush()
    session.add(
        Batch(
            project_id=project.id,
            row_count=10,
            source="upload",
            storage_path="x.parquet",
            content_hash="deadbeef",
            status="processing",
        )
    )
    session.commit()
    session.close()

    with TestClient(app) as c:  # lifespan sweep runs on startup
        assert c.get("/health").status_code == 200
    session = factory()
    try:
        batch = session.query(Batch).one()
        assert batch.status == "failed"
        assert "startup" in (batch.error_message or "")
    finally:
        session.close()
        engine.dispose()


def test_oversized_request_body_rejected_413(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'body.db'}",
        storage_dir=tmp_path / "storage",
        auth_disabled=True,
        max_upload_mb=1,  # body limit = 1MB + 5MB overhead
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        resp = c.post(
            "/api/v1/projects",
            content=b"x" * (7 * 1024 * 1024),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413
        assert resp.headers["X-Request-ID"]
    app.state.engine.dispose()


def test_overlong_request_id_is_replaced(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'rid.db'}",
        storage_dir=tmp_path / "storage",
        auth_disabled=True,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        resp = c.get("/health", headers={"X-Request-ID": "x" * 500})
        assert resp.status_code == 200
        assert len(resp.headers["X-Request-ID"]) == 32  # fresh uuid4 hex, not echoed
        ok = c.get("/health", headers={"X-Request-ID": "my-trace-123"})
        assert ok.headers["X-Request-ID"] == "my-trace-123"
    app.state.engine.dispose()


def test_chunked_oversize_body_returns_413_not_500(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'chunk.db'}",
        storage_dir=tmp_path / "storage",
        auth_disabled=True,
        max_upload_mb=1,  # body limit = 1MB + 5MB overhead = 6MB
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)

    def chunks():
        for _ in range(8):
            yield b"x" * (1024 * 1024)

    with TestClient(app) as c:
        resp = c.post(
            "/api/v1/projects",
            content=chunks(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413, resp.text[:500]
        assert resp.headers["X-Request-ID"]
    app.state.engine.dispose()
