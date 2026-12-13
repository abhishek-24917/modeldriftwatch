"""Streaming endpoints: background stream manager + SSE, simulation, event history."""

import asyncio
import ipaddress
import json
import logging
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from modeldriftwatch.app.api.helpers import get_project_or_404
from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Project, StreamEvent
from modeldriftwatch.app.db.repositories import active_model_version
from modeldriftwatch.app.deps import get_app_settings, get_db, require_api_key
from modeldriftwatch.app.schemas.streaming import (
    SimulateRequest,
    StreamEventOut,
    StreamRowsOut,
    StreamRowsRequest,
    StreamStartRequest,
    StreamStatusOut,
)
from modeldriftwatch.app.services.streaming.adwin_monitor import (
    ErrorStreamMonitor,
    FeatureADWINMonitor,
    StreamEventData,
    StreamProcessor,
)
from modeldriftwatch.app.services.streaming.manager import StreamManager
from modeldriftwatch.app.services.streaming.simulator import generate_scenario

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects/{project_id}", tags=["stream"])

_MANAGERS: dict[int, StreamManager] = {}

# Demo-simulation rate limiting (per-IP sliding hour window, in-process).
_DEMO_HITS: dict[str, list[float]] = {}
_DEMO_LOCK = threading.Lock()
_DEMO_MAX_KEYS = 10_000
DEMO_PROJECT_NAME = "demo-electricity"
DEMO_MAX_ROWS = 20_000


# /stream/series cache (~1s per stream): repeated unauthenticated polls
# must not rebuild a DataFrame from the retained ring buffer every call.
_SERIES_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
_SERIES_CACHE_LOCK = threading.Lock()
SERIES_CACHE_TTL_SECONDS = 1.0


def _series_cache_get(project_id: int, now: float) -> dict[str, Any] | None:
    with _SERIES_CACHE_LOCK:
        entry = _SERIES_CACHE.get(project_id)
        if entry is not None and now - entry[0] < SERIES_CACHE_TTL_SECONDS:
            return entry[1]
        return None


def _series_cache_put(project_id: int, payload: dict[str, Any], now: float) -> None:
    with _SERIES_CACHE_LOCK:
        _SERIES_CACHE[project_id] = (now, payload)


def _series_cache_clear(project_id: int) -> None:
    """Drop a project's cached series payload (stream start/stop/replace)."""
    with _SERIES_CACHE_LOCK:
        _SERIES_CACHE.pop(project_id, None)


def _demo_rate_ok(key: str, limit: int) -> bool:
    now = time.time()
    with _DEMO_LOCK:
        # Evict stale IPs (all hits expired) and cap total tracked keys.
        # Live (non-expired) buckets are NEVER evicted to make room: a flood
        # of fresh keys must not reset a legitimate caller's quota. At
        # capacity, new keys fail closed (rejected until entries expire).
        for stale_key in [
            k for k, hits in _DEMO_HITS.items() if all(now - t >= 3600 for t in hits)
        ]:
            del _DEMO_HITS[stale_key]
        if key not in _DEMO_HITS and len(_DEMO_HITS) >= _DEMO_MAX_KEYS:
            return False
        hits = [t for t in _DEMO_HITS.get(key, []) if now - t < 3600]
        if len(hits) >= limit:
            _DEMO_HITS[key] = hits
            return False
        hits.append(now)
        _DEMO_HITS[key] = hits
        return True


def _bucket_ip(ip: str) -> str:
    """Rate-limit bucket key for an IP: IPv6 addresses share their /64
    (privacy-extension addresses must not mint fresh buckets); IPv4 and
    unparsable values pass through unchanged."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if isinstance(addr, ipaddress.IPv6Address):
        return str(ipaddress.ip_network(f"{addr}/64", strict=False).network_address)
    return ip


def _client_ip(request: Request, settings: Settings) -> str:
    """Client IP for rate limiting.

    Precedence: (1) DRIFTWATCH_CLIENT_IP_HEADER when set (platform header
    such as True-Client-IP / CF-Connecting-IP, first value); (2) X-Forwarded
    -For under DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT=N — the client is
    the leftmost entry of the rightmost N entries appended by trusted
    proxies, forged entries further left ignored; (3) direct peer.
    N=0 (default, incl. local `serve`) never trusts XFF. IPv6 results are
    bucketed by /64. With DRIFTWATCH_DEBUG_CLIENT_IP=true, derivation
    diagnostics are logged (never returned in any response).
    """
    peer = request.client.host if request.client else "unknown"
    headers = request.headers
    forwarded = headers.get("x-forwarded-for", "")
    xff_entries = [p.strip() for p in forwarded.split(",") if p.strip()]

    derived = peer
    source = "peer"
    if settings.client_ip_header:
        raw = headers.get(settings.client_ip_header, "")
        first = raw.split(",")[0].strip() if raw else ""
        if first:
            try:
                ipaddress.ip_address(first)
            except ValueError:
                pass  # invalid header value: ignore it, fall back below
            else:
                derived = first
                source = f"header:{settings.client_ip_header}"
    if source == "peer" and settings.forwarded_trusted_proxy_count > 0 and xff_entries:
        count = settings.forwarded_trusted_proxy_count
        derived = xff_entries[max(0, len(xff_entries) - count)]
        source = "x-forwarded-for"

    bucketed = _bucket_ip(derived)
    if settings.debug_client_ip:
        logger.info(
            "client_ip_debug source=%s derived=%s bucket=%s peer=%s xff_entries=%d "
            "true_client_ip_present=%s cf_connecting_ip_present=%s trusted_proxy_count=%d",
            source,
            derived,
            bucketed,
            peer,
            len(xff_entries),
            "true-client-ip" in headers,
            "cf-connecting-ip" in headers,
            settings.forwarded_trusted_proxy_count,
        )
    return bucketed


def _valid_key(request: Request, settings: Settings) -> bool:
    if settings.auth_disabled:
        return True
    presented = request.headers.get("X-API-Key") or ""
    return bool(settings.api_key) and secrets.compare_digest(presented, settings.api_key)


def require_write_or_demo_simulation(
    request: Request, consume_quota: bool = True, bucket: str = "simulation"
) -> None:
    """Gate for stream start/simulate (and stream controls, bucket="control").

    A valid API key always passes. Without one, the opt-in demo-simulation
    mode (DRIFTWATCH_DEMO_SIMULATION=true) allows only these simulator
    endpoints, rate-limited per client IP per hour (controls get a separate,
    larger bucket so pause/resume/stop stay usable after a start).
    """
    settings = get_app_settings(request)
    if _valid_key(request, settings):
        return
    if settings.demo_simulation:
        ip = _client_ip(request, settings)
        if consume_quota:
            limit = settings.demo_simulation_rate_limit_per_hour
            if bucket == "control":
                limit = max(limit * 10, 60)
            if not _demo_rate_ok(f"{bucket}:{ip}", limit):
                raise HTTPException(
                    status_code=429,
                    detail="Demo simulation rate limit exceeded; try again later or provide an API key.",
                )
        return
    raise HTTPException(
        status_code=401,
        detail="Missing or invalid X-API-Key header (stream writes require a key on this deployment).",
    )


def require_demo_simulation_write(request: Request) -> None:
    require_write_or_demo_simulation(request, consume_quota=True, bucket="simulation")


def require_demo_simulation_control(request: Request) -> None:
    require_write_or_demo_simulation(request, consume_quota=True, bucket="control")


def _require_demo_project(request: Request, settings: Settings, project: Project) -> None:
    """Anonymous demo callers may only touch the seeded demo project."""
    if _valid_key(request, settings):
        return
    if settings.demo_simulation and project.name == DEMO_PROJECT_NAME:
        return
    raise HTTPException(
        status_code=401,
        detail="Anonymous demo simulation is limited to the seeded demo project.",
    )


def _require_demo_row_cap(request: Request, settings: Settings, n_rows: int) -> None:
    if _valid_key(request, settings):
        return
    if settings.demo_simulation and n_rows > DEMO_MAX_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Demo simulation n_rows is capped at {DEMO_MAX_ROWS}.",
        )


def _build_processor(
    project: Project, db: Session, frame: pd.DataFrame, delta: float
) -> StreamProcessor:
    numeric = ["temperature"]
    model = active_model_version(db, project.id)
    schema: dict[str, str] = (model.feature_schema if model and model.feature_schema else {}) or {}
    for col, role in schema.items():
        if role == "numerical" and col in frame.columns and col not in numeric:
            numeric.append(col)
    prediction_col = "prediction" if "prediction" in frame.columns else None
    target_col = "consumption" if "consumption" in frame.columns else None
    if target_col is None:
        targets = [c for c, r in schema.items() if r == "target" and c in frame.columns]
        target_col = targets[0] if targets else None
    error_monitor = (
        ErrorStreamMonitor(task_type=project.task_type, delta=delta)
        if prediction_col and target_col
        else None
    )
    return StreamProcessor(
        feature_monitor=FeatureADWINMonitor(numeric, delta=delta),
        error_monitor=error_monitor,
        prediction_column=prediction_col,
        target_column=target_col,
    )


def _project_schema(db: Session, project_id: int) -> dict[str, str]:
    model = active_model_version(db, project_id)
    schema: dict[str, str] = (model.feature_schema if model and model.feature_schema else {}) or {}
    return schema


def _build_ingestion_processor(
    project: Project, db: Session, delta: float
) -> tuple[StreamProcessor, dict[str, str]]:
    """Processor for real pushed rows, built from the model feature_schema.

    Numerical features get ADWIN monitors; the error monitor engages when
    the schema has both a prediction and a target column. Categorical
    values pass through untouched (the error monitor compares them as
    strings; ADWIN only ever sees numeric columns).
    """
    schema = _project_schema(db, project.id)
    if not schema:
        raise HTTPException(
            status_code=422,
            detail=(
                "Project has no feature schema yet; upload reference data first "
                "so pushed rows can be validated against it."
            ),
        )
    numeric = [c for c, r in schema.items() if r == "numerical"]
    predictions = [c for c, r in schema.items() if r == "prediction"]
    targets = [c for c, r in schema.items() if r == "target"]
    prediction_col = predictions[0] if predictions else None
    target_col = targets[0] if targets else None
    error_monitor = (
        ErrorStreamMonitor(task_type=project.task_type, delta=delta)
        if prediction_col and target_col
        else None
    )
    processor = StreamProcessor(
        feature_monitor=FeatureADWINMonitor(numeric, delta=delta),
        error_monitor=error_monitor,
        prediction_column=prediction_col,
        target_column=target_col,
    )
    return processor, schema


def _validate_pushed_rows(records: list[dict[str, Any]], schema: dict[str, str]) -> None:
    """Unknown columns and non-numeric numerical values → 422 (lists offenders)."""
    allowed = set(schema) | {"timestamp"}
    unknown = sorted({key for row in records for key in row if key not in allowed})
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown column(s) not in the project feature schema: {unknown}. "
                f"Allowed columns: {sorted(allowed)}."
            ),
        )
    numeric = [c for c, r in schema.items() if r == "numerical"]
    bad: set[str] = set()
    for row in records:
        for col in numeric:
            value = row.get(col)
            if value is None:
                continue
            try:
                float(value)
            except (TypeError, ValueError):
                bad.add(col)
    if bad:
        raise HTTPException(
            status_code=422,
            detail=f"Non-numeric value(s) in numerical feature column(s): {sorted(bad)}.",
        )


def _event_to_row(
    session_factory: sessionmaker[Session], project_id: int
) -> Callable[[StreamEventData, Any], None]:
    def persist(event: StreamEventData, row: Any) -> None:
        ts: datetime | None = None
        if isinstance(row, dict):
            raw = row.get("timestamp")
            if isinstance(raw, pd.Timestamp):
                ts = raw.to_pydatetime()
            elif isinstance(raw, datetime):
                ts = raw
        session = session_factory()
        try:
            session.add(
                StreamEvent(
                    project_id=project_id,
                    feature=event.feature,
                    detector=event.detector,
                    index_in_stream=event.index,
                    timestamp=ts,
                    detected_at_value=float(event.value),
                    params=event.params,
                )
            )
            session.commit()
        finally:
            session.close()

    return persist


@router.post(
    "/stream/start",
    response_model=StreamStatusOut,
    status_code=201,
    dependencies=[Depends(require_demo_simulation_write)],
)
async def start_stream(
    project_id: int,
    payload: StreamStartRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> StreamStatusOut:
    project = get_project_or_404(db, project_id)
    if payload.source == "ingestion" and not _valid_key(request, settings):
        # Real-row ingestion is a write of caller data, not demo simulation:
        # anonymous demo mode never covers it (even on the demo project).
        raise HTTPException(
            status_code=401,
            detail="Ingestion streams require a valid API key; anonymous demo simulation covers the simulator only.",
        )
    _require_demo_project(request, settings, project)
    _require_demo_row_cap(request, settings, payload.n_rows)
    if settings.require_single_worker and settings.multiworker_detected:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live streams require a single-worker deployment: stream state is "
                "per-process . Run with one worker, or set "
                "DRIFTWATCH_REQUIRE_SINGLE_WORKER=false to accept per-worker state."
            ),
        )
    existing = _MANAGERS.get(project_id)
    if existing is not None and existing.status in {"running", "paused"}:
        raise HTTPException(status_code=409, detail="A stream is already active for this project.")
    _series_cache_clear(project_id)  # new/replacement stream: never serve the old one's payload
    factory: sessionmaker[Session] = request.app.state.session_factory
    if payload.source == "ingestion":
        # No scenario is generated; the manager waits for pushed rows.
        processor, schema = await run_in_threadpool(
            _build_ingestion_processor, project, db, payload.delta
        )
        manager = StreamManager(
            processor,
            pd.DataFrame(columns=list(schema.keys())),
            on_event=_event_to_row(factory, project_id),
            source="ingestion",
            row_queue_maxsize=settings.stream_row_queue_maxsize,
            max_retained_rows=settings.stream_max_retained_rows,
        )
        _MANAGERS[project_id] = manager
        manager.start()
        return StreamStatusOut(**manager.snapshot())
    # Scenario generation + ADWIN construction are CPU-bound; keep them off
    # the event loop (sync def endpoints would also work, but starting the
    # manager needs the running loop this async context provides).
    try:
        simulation = await run_in_threadpool(
            generate_scenario, payload.scenario, seed=payload.seed, n_rows=payload.n_rows
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    processor = await run_in_threadpool(
        _build_processor, project, db, simulation.frame, payload.delta
    )
    manager = StreamManager(
        processor,
        simulation.frame,
        on_event=_event_to_row(factory, project_id),
        rows_per_second=payload.rows_per_second,
        injections=simulation.injections,
    )
    _MANAGERS[project_id] = manager
    manager.start()
    return StreamStatusOut(**manager.snapshot())


@router.post(
    "/stream/rows",
    response_model=StreamRowsOut,
    status_code=202,
    dependencies=[Depends(require_api_key)],
)
async def push_stream_rows(
    project_id: int,
    payload: StreamRowsRequest,
    db: Annotated[Session, Depends(get_db)],
) -> StreamRowsOut:
    """Push real rows into the project's active ingestion stream.

    Rows are validated against the model feature_schema (unknown columns
    → 422) and processed in arrival order by the stream's detectors;
    events persist and fan out over SSE exactly like simulator events.
    """
    get_project_or_404(db, project_id)
    manager = _MANAGERS.get(project_id)
    if (
        manager is None
        or manager.source != "ingestion"
        or manager.status
        not in {
            "running",
            "paused",
        }
    ):
        raise HTTPException(
            status_code=409,
            detail=(
                "No active ingestion stream for this project; start one with "
                'POST /stream/start {"source": "ingestion"} first.'
            ),
        )
    records = payload.records()
    _validate_pushed_rows(records, _project_schema(db, project_id))
    try:
        accepted = await manager.push_rows(records)
    except asyncio.QueueFull:
        raise HTTPException(
            status_code=429,
            detail=(
                "Ingestion queue is full (stream is processing pushed rows more "
                "slowly than they arrive); retry after a short pause."
            ),
            headers={"Retry-After": "1"},
        ) from None
    snap = manager.snapshot()
    return StreamRowsOut(
        accepted=accepted,
        status=str(snap["status"]),
        index=int(snap["index"]),
        n_rows=int(snap["n_rows"]),
        n_events=int(snap["n_events"]),
    )


@router.post(
    "/stream/pause",
    response_model=StreamStatusOut,
    dependencies=[Depends(require_demo_simulation_control)],
)
async def pause_stream(
    project_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> StreamStatusOut:
    project = get_project_or_404(db, project_id)
    _require_demo_project(request, settings, project)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        raise HTTPException(status_code=404, detail="No stream session for this project.")
    manager.pause()
    return StreamStatusOut(**manager.snapshot())


@router.post(
    "/stream/resume",
    response_model=StreamStatusOut,
    dependencies=[Depends(require_demo_simulation_control)],
)
async def resume_stream(
    project_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> StreamStatusOut:
    project = get_project_or_404(db, project_id)
    _require_demo_project(request, settings, project)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        raise HTTPException(status_code=404, detail="No stream session for this project.")
    manager.resume()
    return StreamStatusOut(**manager.snapshot())


@router.post(
    "/stream/stop",
    response_model=StreamStatusOut,
    dependencies=[Depends(require_demo_simulation_control)],
)
async def stop_stream(
    project_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> StreamStatusOut:
    project = get_project_or_404(db, project_id)
    _require_demo_project(request, settings, project)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        raise HTTPException(status_code=404, detail="No stream session for this project.")
    await manager.stop()
    _series_cache_clear(project_id)
    return StreamStatusOut(**manager.snapshot())


@router.get("/stream/status", response_model=StreamStatusOut)
def stream_status(project_id: int, db: Annotated[Session, Depends(get_db)]) -> StreamStatusOut:
    get_project_or_404(db, project_id)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        return StreamStatusOut(status="none")
    return StreamStatusOut(**manager.snapshot())


@router.get("/stream/events/history", response_model=list[StreamEventOut])
def stream_history(
    project_id: int,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[StreamEvent]:
    get_project_or_404(db, project_id)
    return (
        db.query(StreamEvent)
        .filter_by(project_id=project_id)
        .order_by(StreamEvent.index_in_stream, StreamEvent.id)
        .limit(limit)
        .all()
    )


@router.get("/stream/series")
def stream_series(project_id: int, db: Annotated[Session, Depends(get_db)]) -> dict[str, Any]:
    """Rolling-mean input data + event markers from the in-memory stream frame."""
    get_project_or_404(db, project_id)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        raise HTTPException(status_code=404, detail="No stream session for this project.")
    now = time.monotonic()
    cached = _series_cache_get(project_id, now)
    if cached is not None:
        return cached
    frame = manager.record_frame()
    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    # Downsample to at most 500 points for charting.
    step = max(1, len(frame) // 500)
    series: dict[str, list[float | None]] = {}
    for col in numeric_cols:
        values = pd.to_numeric(frame[col], errors="coerce")
        rolled = values.rolling(window=max(5, step * 10), min_periods=1).mean()
        series[col] = [(None if pd.isna(v) else float(v)) for v in rolled.iloc[::step].tolist()]
    # Output is capped: series points downsampled to ~500, indices are true
    # stream indices within the retained window, and event markers are
    # limited to the retained window (most recent 500).
    offset = manager.retained_start_index if manager.source == "ingestion" else 0
    visible_events = [e for e in manager.events if e.index >= offset][-500:]
    payload = {
        "status": manager.status,
        "step": step,
        "indices": list(range(offset, offset + len(frame), step)),
        "series": series,
        "events": [_event_payload(e) for e in visible_events],
        "injections": manager.injections,
    }
    _series_cache_put(project_id, payload, now)
    return payload


@router.get("/stream/events")
async def stream_events_sse(
    project_id: int, db: Annotated[Session, Depends(get_db)]
) -> StreamingResponse:
    """SSE: replays in-memory events, then tails live ones until the stream finishes."""
    get_project_or_404(db, project_id)
    manager = _MANAGERS.get(project_id)
    if manager is None:
        raise HTTPException(status_code=404, detail="No stream session for this project.")

    async def generate() -> AsyncIterator[str]:
        queue = manager.subscribe()
        try:
            yield f"event: meta\ndata: {json.dumps({'injections': manager.injections, 'status': manager.status})}\n\n"
            for past in list(manager.events):
                yield f"event: stream_event\ndata: {json.dumps(_event_payload(past))}\n\n"
            idle_rounds = 0
            while idle_rounds < 40:  # ~20s max idle tail
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    idle_rounds += 1
                    if manager.status in {"completed", "stopped", "error"}:
                        break
                    yield ": ping\n\n"
                    continue
                idle_rounds = 0
                yield f"event: stream_event\ndata: {json.dumps(_event_payload(event))}\n\n"
            yield f"event: done\ndata: {json.dumps(manager.snapshot())}\n\n"
        finally:
            manager.unsubscribe(queue)

    return StreamingResponse(generate(), media_type="text/event-stream")


def _event_payload(event: StreamEventData) -> dict[str, Any]:
    return {
        "feature": event.feature,
        "detector": event.detector,
        "index": event.index,
        "value": event.value,
        "params": event.params,
    }


@router.post("/simulate", dependencies=[Depends(require_demo_simulation_write)])
def simulate(
    project_id: int,
    payload: SimulateRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    """Synchronous simulation over a generated scenario (deterministic, seeded)."""
    project = get_project_or_404(db, project_id)
    _require_demo_project(request, settings, project)
    _require_demo_row_cap(request, settings, payload.n_rows)
    try:
        simulation = generate_scenario(payload.scenario, seed=payload.seed, n_rows=payload.n_rows)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    processor = _build_processor(project, db, simulation.frame, payload.delta)
    factory: sessionmaker[Session] = request.app.state.session_factory
    persist = _event_to_row(factory, project_id)
    events: list[StreamEventData] = []
    for idx, row in enumerate(simulation.frame.to_dict("records")):
        for event in processor.process_row(row, idx):
            events.append(event)
            persist(event, row)
    return {
        "scenario": simulation.scenario,
        "seed": simulation.seed,
        "n_rows": simulation.frame.shape[0],
        "injections": simulation.injections,
        "events": [_event_payload(e) for e in events],
        "n_events": len(events),
    }
