"""FastAPI application factory.

Middleware: request-id propagation + structured JSON access logs.
Errors: consistent envelope ``{"error": {"code", "message", "request_id"}}``.
Routers are thin adapters over the services layer (no business logic here).
"""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Mapping, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from modeldriftwatch.app import __version__
from modeldriftwatch.app.api.health import router as health_router
from modeldriftwatch.app.config import Settings, get_settings
from modeldriftwatch.app.db.session import make_engine, make_session_factory

logger = logging.getLogger("driftwatch")


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Pure-ASGI request-body cap: 413 before the body is fully spooled.

    Rejects by declared Content-Length up front, and counts streamed bytes
    for chunked bodies, aborting as soon as the cap is exceeded.
    """

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    @property
    def state(self) -> Any:
        return self.app.state

    async def __call__(self, scope: MutableMapping[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])
        }
        declared = headers.get("content-length", "")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._send_413(scope, send)
            return
        total = 0
        started = False
        responded_413 = False

        async def counting_receive() -> Any:
            nonlocal total, responded_413
            message = await receive()
            if message.get("type") == "http.request":
                total += len(message.get("body", b""))
                if total > self.max_bytes and not responded_413:
                    # Send the 413 ourselves *before* raising, so downstream
                    # handlers (which may turn the exception into 400/500
                    # envelopes) cannot mask the real status.
                    responded_413 = True
                    await self._send_413(scope, send)
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: MutableMapping[str, Any]) -> None:
            nonlocal started
            if responded_413:
                return  # swallow app's late response attempt after our 413
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            if not started and not responded_413:
                await self._send_413(scope, send)

    async def _send_413(self, scope: MutableMapping[str, Any], send: Any) -> None:
        request_id = scope.get("state", {}).get("request_id", uuid.uuid4().hex)
        body = json.dumps(
            {
                "error": {
                    "code": "payload_too_large",
                    "message": f"Request body exceeds the {self.max_bytes} byte limit.",
                    "request_id": request_id,
                }
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class RequestIdMiddleware:
    """Pure-ASGI request-id + security-header middleware.

    Unlike BaseHTTPMiddleware it does not buffer responses and it injects
    headers on every response start — including error-envelope 500s from
    the registered exception handlers .
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    @property
    def state(self) -> Any:
        """Delegate to the wrapped app (tests/deps reach app.state)."""
        return self.app.state

    async def __call__(self, scope: MutableMapping[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw_headers = {
            k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])
        }
        presented = raw_headers.get("x-request-id") or ""
        # Bound echoed ids: overlong/non-printable values are replaced, not reflected.
        if len(presented) > 128 or not all(32 <= ord(c) < 127 for c in presented):
            presented = ""
        request_id = presented or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        start = time.perf_counter()
        status = 500

        async def send_wrapper(message: MutableMapping[str, Any]) -> None:
            nonlocal status
            if message.get("type") == "http.response.start":
                status = int(message.get("status", 500))
                skip = {
                    b"x-request-id",
                    b"x-content-type-options",
                    b"x-frame-options",
                    b"referrer-policy",
                }
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in skip]
                headers += [
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                ]
                message = {**message, "headers": headers}
            elif message.get("type") == "http.response.body" and not message.get(
                "more_body", False
            ):
                logger.info(
                    "request",
                    extra={
                        "request_id": request_id,
                        "method": scope.get("method"),
                        "path": scope.get("path"),
                        "status": status,
                        "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                    },
                )
            await send(message)

        await self.app(scope, receive, send_wrapper)


class JsonFormatter(logging.Formatter):
    """One-line JSON log records (request_id injected via record attribute)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        for field in ("method", "path", "status", "duration_ms"):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)


def _error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    headers: dict[str, str] | Mapping[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers=headers,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    stop_event = None
    task = None
    settings: Settings | None = getattr(app.state, "settings", None)
    if settings is not None and settings.detected_worker_count() != settings.expected_workers:
        logger.warning(
            "worker-count mismatch: detected %s worker(s) via env, expected %s — "
            "stream manager and report scheduler are single-process per worker "
            "and will diverge across workers ",
            settings.detected_worker_count(),
            settings.expected_workers,
            extra={"request_id": "startup"},
        )
    # Startup sweep: batches left pending/processing by a crashed previous
    # process (background analysis) are marked failed instead of stranded.
    factory = getattr(app.state, "session_factory", None)
    if factory is not None:
        try:
            from modeldriftwatch.app.db.models import Batch

            session = factory()
            try:
                stale = (
                    session.query(Batch).filter(Batch.status.in_(["pending", "processing"])).all()
                )
                for stale_batch in stale:
                    stale_batch.status = "failed"
                    stale_batch.error_message = (
                        "marked failed on startup: previous process exited "
                        "before background analysis completed"
                    )
                if stale:
                    session.commit()
                    logger.warning(
                        "marked %s stale background batch(es) failed on startup",
                        len(stale),
                        extra={"request_id": "startup"},
                    )
            finally:
                session.close()
        except Exception:
            logger.warning(
                "stale-batch sweep skipped (tables may not exist yet)",
                extra={"request_id": "startup"},
            )
    if settings is not None and settings.report_scheduler_enabled:
        import asyncio

        from modeldriftwatch.app.services.reports.scheduler import run_scheduler

        stop_event = asyncio.Event()
        task = asyncio.create_task(run_scheduler(app.state.session_factory, settings, stop_event))
        app.state.report_scheduler_task = task
    yield
    if stop_event is not None:
        stop_event.set()
    if task is not None:
        task.cancel()
    engine = getattr(app.state, "engine", None)
    if engine is not None:
        engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()

    app = FastAPI(
        title="ModelDriftWatch",
        version=__version__,
        description=(
            "ML monitoring: data drift, prediction drift, concept-drift signals, and "
            "measured performance degradation — with explainable recommendations. "
            "Data drift is not accuracy loss; see docs/methodology.md."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = make_engine(settings)
    app.state.session_factory = make_session_factory(app.state.engine)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=settings.cors_origin_list != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # NOTE: RequestIdMiddleware wraps the whole app at return time (below),
    # outside ServerErrorMiddleware, so even unhandled-exception 500s get
    # request-id + security headers. CORS stays a normal user middleware.

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        code = "http_error" if exc.status_code < 500 else "internal_error"
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return _error_response(exc.status_code, code, message, request_id, headers=exc.headers)

    from modeldriftwatch.app.optional import OptionalDependencyError

    @app.exception_handler(OptionalDependencyError)
    async def optional_dependency_handler(
        request: Request, exc: OptionalDependencyError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        return _error_response(503, "optional_dependency_missing", str(exc), request_id)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": exc.errors(),
                    "request_id": request_id,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        logger.exception("unhandled error", extra={"request_id": request_id})
        return _error_response(500, "internal_error", "Internal server error.", request_id)

    from modeldriftwatch.app.api.batches import router as batches_router
    from modeldriftwatch.app.api.benchmarks import router as benchmarks_router
    from modeldriftwatch.app.api.challengers import router as challengers_router
    from modeldriftwatch.app.api.datasets import router as datasets_router
    from modeldriftwatch.app.api.drift_runs import router as drift_runs_router
    from modeldriftwatch.app.api.model_versions import router as model_versions_router
    from modeldriftwatch.app.api.performance import router as performance_router
    from modeldriftwatch.app.api.projects import router as projects_router
    from modeldriftwatch.app.api.recommendations import router as recommendations_router
    from modeldriftwatch.app.api.reports import router as reports_router
    from modeldriftwatch.app.api.stream import router as stream_router

    api_v1 = APIRouter(prefix="/api/v1")
    for _router in (
        projects_router,
        model_versions_router,
        datasets_router,
        batches_router,
        drift_runs_router,
        performance_router,
        stream_router,
        challengers_router,
        recommendations_router,
        reports_router,
        benchmarks_router,
    ):
        api_v1.include_router(_router)
    app.include_router(health_router)
    app.include_router(api_v1)

    from pathlib import Path

    frontend_dir = Path(__file__).parent / "static"
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="static")

    body_limit = settings.max_upload_mb * 1024 * 1024 + 5 * 1024 * 1024
    return RequestIdMiddleware(BodySizeLimitMiddleware(app, body_limit))  # type: ignore[return-value]


app = create_app()
