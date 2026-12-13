"""Async per-project stream manager: bounded queues, pause/resume/stop, SSE fan-out.

One background ``asyncio`` task per project feeds rows through a
``StreamProcessor``. Events go to (a) the persistence callback and (b) every
live subscriber queue (bounded — slow consumers drop oldest-first via
``put_nowait`` with drop counting in the emitted meta event, never blocking
the producer). Pause/resume use an ``asyncio.Event`` gate checked per row.
"""

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Callable
from typing import Any

import pandas as pd

from modeldriftwatch.app.services.streaming.adwin_monitor import StreamEventData, StreamProcessor

logger = logging.getLogger(__name__)

# Rows processed per off-loop batch in ingestion mode.
INGESTION_BATCH_SIZE = 100


class StreamManager:
    def __init__(
        self,
        processor: StreamProcessor,
        frame: pd.DataFrame,
        on_event: Callable[[StreamEventData, Any], None] | None = None,
        rows_per_second: float | None = None,
        injections: list[dict[str, Any]] | None = None,
        source: str = "simulator",
        row_queue_maxsize: int = 10_000,
        max_retained_rows: int | None = None,
    ) -> None:
        self.processor = processor
        self.frame = frame
        self.on_event = on_event
        self.rows_per_second = rows_per_second
        self.injections = injections or []
        # "simulator": rows come from frame. "ingestion": rows arrive via
        # push_rows() into a bounded queue (pushes beyond capacity raise
        # asyncio.QueueFull -> HTTP 429) and processed rows accumulate in a
        # ring buffer capped at max_retained_rows (None = unbounded, the
        # simulator default). Ingestion state is in-memory only: queued,
        # unprocessed rows are LOST on restart; detected events persist.
        self.source = source
        self.row_queue_maxsize = row_queue_maxsize
        self.max_retained_rows = max_retained_rows
        self._records: deque[dict[str, Any]] = deque(maxlen=max_retained_rows)
        self._row_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=row_queue_maxsize)
        self.status = "created"  # created | running | paused | stopped | completed | error
        self.index = 0
        self._processed_total = 0
        self._event_buf: deque[StreamEventData] = deque(maxlen=max_retained_rows)
        self._event_total = 0
        self.dropped_events = 0
        self._subscribers: list[asyncio.Queue[StreamEventData]] = []
        self._pause_gate = asyncio.Event()
        self._pause_gate.set()
        self._task: asyncio.Task[None] | None = None
        self._stop_requested = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._task is not None and not self._task.done():
            raise RuntimeError("Stream is already running.")
        self.status = "running"
        self._task = asyncio.get_running_loop().create_task(self._run())

    @property
    def events(self) -> list[StreamEventData]:
        """Retained events (ring buffer in ingestion mode; full list otherwise)."""
        return list(self._event_buf)

    @property
    def retained_start_index(self) -> int:
        """Stream index of the oldest retained ingested row."""
        return self._processed_total - len(self._records)

    async def push_rows(self, records: list[dict[str, Any]]) -> int:
        """Enqueue real rows for an ingestion stream (arrival order preserved).

        Raises asyncio.QueueFull without enqueueing anything when the push
        would exceed the bounded queue — the API maps this to 429.
        """
        if self.source != "ingestion":
            raise RuntimeError("Rows can only be pushed to an ingestion stream.")
        if self._row_queue.qsize() + len(records) > self.row_queue_maxsize:
            raise asyncio.QueueFull
        for record in records:
            self._row_queue.put_nowait(record)
        return len(records)

    def record_frame(self) -> pd.DataFrame:
        """Frame for /stream/series: simulator frame, or retained pushed rows."""
        if self.source == "ingestion":
            return pd.DataFrame(list(self._records))
        return self.frame

    def _process_batch(
        self, batch: list[dict[str, Any]], start_index: int
    ) -> list[tuple[StreamEventData, dict[str, Any]]]:
        """Process one batch (run off-loop via asyncio.to_thread)."""
        results: list[tuple[StreamEventData, dict[str, Any]]] = []
        for offset, row in enumerate(batch):
            for event in self.processor.process_row(row, start_index + offset):
                results.append((event, row))
        return results

    async def _run_ingestion(self) -> None:
        try:
            while not self._stop_requested:
                # Gate BEFORE dequeuing: while paused the bounded queue
                # stays full, so producers get a clean 429 backpressure.
                await self._pause_gate.wait()
                try:
                    first = await asyncio.wait_for(self._row_queue.get(), timeout=0.5)
                except TimeoutError:
                    continue
                if self.status == "paused":
                    self.status = "running"
                batch = [first]
                while len(batch) < INGESTION_BATCH_SIZE:
                    try:
                        batch.append(self._row_queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                # CPU-bound detector work runs off the event loop in
                # batches, so one large push cannot stall other requests.
                results = await asyncio.to_thread(self._process_batch, batch, self.index)
                self._records.extend(batch)
                for event, row in results:
                    self._emit(event, row)
                self.index += len(batch)
                self._processed_total += len(batch)
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.status = "stopped"
            raise
        except Exception:
            self.status = "error"
            logger.exception("ingestion stream manager failed for project stream")
            raise

    async def _run(self) -> None:
        if self.source == "ingestion":
            await self._run_ingestion()
            return
        records = self.frame.to_dict("records")
        try:
            for idx, row in enumerate(records):
                if self._stop_requested:
                    self.status = "stopped"
                    return
                await self._pause_gate.wait()
                if self.status == "paused":
                    self.status = "running"
                self.index = idx
                for event in self.processor.process_row(row, idx):
                    self._emit(event, row)
                if self.rows_per_second:
                    await asyncio.sleep(1.0 / max(float(self.rows_per_second), 1e-6))
                elif idx % 200 == 0:
                    await asyncio.sleep(0)  # yield without slowing fast streams
            self.status = "completed"
        except asyncio.CancelledError:
            self.status = "stopped"
            raise
        except Exception:
            self.status = "error"
            logger.exception("stream manager failed for project stream")
            raise

    def _emit(self, event: StreamEventData, row: dict[str, Any]) -> None:
        self._event_buf.append(event)
        self._event_total += 1
        if self.on_event is not None:
            try:
                self.on_event(event, row)
            except Exception:
                logger.exception("stream event persistence callback failed")
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                self.dropped_events += 1
                try:
                    queue.get_nowait()  # drop oldest for this subscriber
                    queue.put_nowait(event)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    def pause(self) -> None:
        if self.status == "running":
            self.status = "paused"
            self._pause_gate.clear()

    def resume(self) -> None:
        if self.status == "paused":
            self._pause_gate.set()

    async def stop(self) -> None:
        self._stop_requested = True
        self._pause_gate.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self.status = "stopped"

    # -- subscriptions / introspection --------------------------------------
    def subscribe(self, maxsize: int = 1000) -> asyncio.Queue[StreamEventData]:
        queue: asyncio.Queue[StreamEventData] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[StreamEventData]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "index": self.index,
            "n_rows": int(self._processed_total)
            if self.source == "ingestion"
            else int(len(self.frame)),
            "n_events": int(self._event_total),
            "dropped_events": self.dropped_events,
            "injections": self.injections,
            "source": self.source,
        }
