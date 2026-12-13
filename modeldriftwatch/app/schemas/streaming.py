"""Streaming/simulator schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Per-request cap for pushed ingestion rows (arrival-order processing).
MAX_PUSH_ROWS = 10_000


class StreamStartRequest(BaseModel):
    # "simulator" generates a scenario; "ingestion" waits for real rows via
    # POST /stream/rows (scenario/n_rows/rows_per_second are then ignored).
    source: Literal["simulator", "ingestion"] = "simulator"
    scenario: str = "sudden_covariate"
    seed: int = 42
    n_rows: int = Field(default=2000, ge=100, le=200_000)
    rows_per_second: float | None = None
    delta: float = 0.002


class StreamRowsRequest(BaseModel):
    """Real rows to push into an active ingestion stream.

    Exactly one shape: ``rows`` (list of JSON objects) or ``columns``
    (columnar ``{name: [values...]}`` with equal-length lists).
    """

    rows: list[dict[str, Any]] | None = Field(default=None, max_length=MAX_PUSH_ROWS)
    columns: dict[str, list[Any]] | None = None

    @model_validator(mode="after")
    def _exactly_one_shape(self) -> "StreamRowsRequest":
        if (self.rows is None) == (self.columns is None):
            raise ValueError("Provide exactly one of 'rows' or 'columns'.")
        if self.rows is not None and len(self.rows) == 0:
            raise ValueError("'rows' must not be empty.")
        if self.columns is not None:
            lengths = {len(v) for v in self.columns.values()}
            if len(lengths) != 1:
                raise ValueError("All 'columns' lists must have the same length.")
            n = lengths.pop() if lengths else 0
            if n == 0 or n > MAX_PUSH_ROWS:
                raise ValueError(f"'columns' must contain 1..{MAX_PUSH_ROWS} rows.")
        return self

    def records(self) -> list[dict[str, Any]]:
        if self.rows is not None:
            return self.rows
        assert self.columns is not None  # validator guarantees one shape
        n = len(next(iter(self.columns.values())))
        return [{name: values[i] for name, values in self.columns.items()} for i in range(n)]


class SimulateRequest(BaseModel):
    scenario: str = "sudden_covariate"
    seed: int = 42
    n_rows: int = Field(default=2000, ge=100, le=200_000)
    delta: float = 0.002


class StreamEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    feature: str
    detector: str
    index_in_stream: int
    timestamp: datetime | None
    detected_at_value: float | None
    params: dict[str, Any] | None


class StreamStatusOut(BaseModel):
    status: str
    index: int = 0
    n_rows: int = 0
    n_events: int = 0
    dropped_events: int = 0
    injections: list[dict[str, Any]] = []
    source: str = "simulator"


class StreamRowsOut(BaseModel):
    accepted: int
    status: str
    index: int = 0
    n_rows: int = 0
    n_events: int = 0
