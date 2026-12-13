"""Application settings (env-prefixed ``DRIFTWATCH_``).

Security default: ``allow_model_upload`` is False — loading joblib/pickle
artifacts executes arbitrary code, so model-file upload stays off unless a
trusted local deployment explicitly enables it (see README "Security" section).
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRIFTWATCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql+psycopg://driftwatch:driftwatch@localhost:5432/driftwatch",
        description="SQLAlchemy database URL (PostgreSQL in prod; SQLite in tests).",
    )

    @model_validator(mode="before")
    @classmethod
    def _fallback_plain_database_url(cls, data: object) -> object:
        """Accept plain DATABASE_URL (common on Render) if DRIFTWATCH_DATABASE_URL is unset."""
        if isinstance(data, dict) and not data.get("database_url"):
            fallback = os.environ.get("DATABASE_URL")
            if fallback:
                data["database_url"] = fallback
        return data

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: object) -> object:
        """Hosted Postgres URLs arrive as postgres:// or postgresql:// (Render/Heroku style).

        Bare postgresql:// makes SQLAlchemy pick the psycopg2 dialect, which we don't
        install — normalize to the psycopg (v3) driver we pin. Verified fix for the
        first Render deploy failure (psycopg connection error at boot).
        """
        if isinstance(value, str):
            if value.startswith("postgres://"):
                return "postgresql+psycopg://" + value[len("postgres://") :]
            if value.startswith("postgresql://"):
                return "postgresql+psycopg://" + value[len("postgresql://") :]
        return value

    api_key: str = Field(
        default="", description="X-API-Key for write endpoints (fail-closed when empty)."
    )
    auth_disabled: bool = Field(
        default=False,
        description="Explicit local-dev opt-out: allow mutating routes with no API key. Never enable on a public deployment.",
    )
    allow_model_upload: bool = Field(
        default=False,
        description="SECURITY: enabling pickle/joblib model upload allows arbitrary code execution.",
    )
    storage_dir: Path = Field(default=Path("data/storage"))
    max_upload_mb: int = 50
    max_rows: int = 1_000_000
    max_columns: int = 500
    max_cells: int = Field(
        default=50_000_000, description="Hard cap on rows*columns per upload frame."
    )
    cors_origins: str = "*"
    report_scheduler_enabled: bool = False
    report_interval_seconds: int = 3600
    # Single-process features (stream manager registry, report scheduler) live
    # in-process; multi-worker deploys would diverge silently .
    require_single_worker: bool = Field(
        default=True,
        description="Refuse stream starts when a multi-worker deployment is detected.",
    )
    expected_workers: int = Field(
        default=1, description="Worker count this deployment is expected to run with."
    )
    # Webhook alerts on recommendation escalation (services/alerts/webhook.py).
    webhook_url: str = Field(
        default="", description="POST target for escalation webhooks; empty disables."
    )
    webhook_signing_secret: str = Field(
        default="", description="HMAC-SHA256 secret for X-ModelDriftWatch-Signature header."
    )
    webhook_cooldown_seconds: int = 3600
    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3
    webhook_retry_backoff_seconds: float = 1.0
    webhook_allow_http: bool = Field(
        default=False, description="Allow http:// webhook URLs (default https only)."
    )
    webhook_allow_private: bool = Field(
        default=False,
        description="Allow webhook hosts resolving to private/loopback IPs (local dev only).",
    )
    webhook_background_dispatch: bool = Field(
        default=True,
        description="Dispatch webhook alerts on a background thread (no retry sleeps in the request path).",
    )
    demo_simulation: bool = Field(
        default=False,
        description="Public-demo mode: allow unauthenticated (rate-limited) stream start/simulate only; all other writes still require the API key.",
    )
    demo_simulation_rate_limit_per_hour: int = Field(
        default=30, description="Max demo simulation starts per client IP per hour."
    )
    stream_row_queue_maxsize: int = Field(
        default=10_000,
        ge=1,
        description="Max unprocessed pushed rows buffered per ingestion stream; pushes beyond this get 429 + Retry-After.",
    )
    stream_max_retained_rows: int = Field(
        default=50_000,
        ge=1,
        description="Ring-buffer retention for pushed rows served by /stream/series; older rows are dropped (events still persist in DB).",
    )
    client_ip_header: str = Field(
        default="",
        description=(
            "Trusted client-IP header name (e.g. True-Client-IP, CF-Connecting-IP) "
            "taking precedence over X-Forwarded-For when set; empty = use XFF logic."
        ),
    )
    debug_client_ip: bool = Field(
        default=False,
        description=(
            "Log client-IP derivation diagnostics (entry counts, peer, header "
            "presence) for the demo rate limiter. Never returned in responses."
        ),
    )
    forwarded_trusted_proxy_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of trusted proxies appending X-Forwarded-For (Render = 1); "
            "0 = never trust the header. Client IP is the leftmost entry of the "
            "trusted-appended segment (rightmost N entries), so forged leftmost "
            "entries cannot spoof a rate-limit bucket."
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()] or ["*"]

    def detected_worker_count(self) -> int:
        """Best-effort worker count from common server env vars (default 1)."""
        for var in ("WEB_CONCURRENCY", "UVICORN_WORKERS", "GUNICORN_WORKERS", "WORKERS"):
            raw = os.environ.get(var, "").strip()
            if raw:
                try:
                    return max(1, int(raw))
                except ValueError:
                    continue
        return 1

    @property
    def multiworker_detected(self) -> bool:
        return self.detected_worker_count() > 1


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
