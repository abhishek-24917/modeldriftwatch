"""Webhook alert delivery: escalation detection, dedupe/cooldown, retries, HMAC.

Fired when a project's recommendation *escalates* to INVESTIGATE or RETRAIN
(rank increases vs the previous recommendation). Delivery failures never fail
the recommendation write that triggered them — they are persisted on the
alert event row (`status="failed"`, `last_error`, `attempts`).
"""

import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
from sqlalchemy.orm import Session

from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Alert, Project
from modeldriftwatch.app.db.models import Recommendation as RecommendationRow

logger = logging.getLogger(__name__)

ACTION_RANK = {"NO_ACTION": 0, "MONITOR": 1, "COLLECT_LABELS": 2, "INVESTIGATE": 3, "RETRAIN": 4}
ESCALATION_ACTIONS = {"INVESTIGATE", "RETRAIN"}


def is_escalation(previous_action: str | None, action: str) -> bool:
    """True when the new action is INVESTIGATE/RETRAIN and ranks above the previous."""
    if action not in ESCALATION_ACTIONS:
        return False
    if previous_action is None:
        return True
    return ACTION_RANK.get(action, -1) > ACTION_RANK.get(previous_action, -1)


def build_payload(project: Project, recommendation: RecommendationRow) -> dict[str, Any]:
    text = (
        f"[ModelDriftWatch] project '{project.name}' recommendation escalated to "
        f"{recommendation.action} ({recommendation.severity}): {recommendation.summary}"
    )
    return {
        # Slack-compatible: `text` is the field Slack incoming webhooks display.
        "text": text,
        "project_id": project.id,
        "project_name": project.name,
        "level": recommendation.severity,
        "action": recommendation.action,
        "recommendation_id": recommendation.id,
        "summary": recommendation.summary,
        "evidence": list(recommendation.evidence or []),
        "confidence": recommendation.confidence,
    }


def sign_body(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class WebhookSSRFError(ValueError):
    """Webhook URL failed the SSRF guard (scheme, credentials, or resolved IPs)."""


def _resolve_ips(host: str, port: int) -> list[str]:
    """Resolve a hostname to IP strings (patchable in tests)."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)]


def validate_webhook_url(url: str, settings: Settings) -> str:
    """Validate and return the host (see validate_and_pin)."""
    host, _pinned_ip = validate_and_pin(url, settings)
    return host


def validate_and_pin(url: str, settings: Settings) -> tuple[str, str]:
    """Validate (see validate_and_pin_all) and return the first pinned IP."""
    host, ips = validate_and_pin_all(url, settings)
    return host, ips[0]


def validate_and_pin_all(url: str, settings: Settings) -> tuple[str, list[str]]:
    """SSRF guard returning (host, pinned_ip) of the first resolved address.

    https-only (unless opted in), no URL credentials, and every resolved IP
    must be globally routable (rejects loopback, private, link-local incl.
    cloud metadata 169.254.169.254, reserved, multicast, unspecified).
    The caller connects to pinned_ip (via _PinnedIPTransport) so a DNS
    rebinding between validation and connect cannot swap in a private IP.
    When webhook_allow_private is set, the hostname itself is returned as
    the pin (no IP pinning in local-dev mode). Raises WebhookSSRFError on
    any failure, including DNS resolution failure (fail closed)."""
    parts = urlsplit(url)
    if parts.username or parts.password:
        raise WebhookSSRFError("webhook URL must not contain credentials")
    scheme = parts.scheme.lower()
    if scheme != "https" and not (scheme == "http" and settings.webhook_allow_http):
        raise WebhookSSRFError(
            "webhook URL must use https (set DRIFTWATCH_WEBHOOK_ALLOW_HTTP=true for local dev)"
        )
    host = parts.hostname or ""
    if not host:
        raise WebhookSSRFError("webhook URL has no host")
    if settings.webhook_allow_private:
        return host, [host]
    if host == "localhost" or host.endswith(".localhost"):
        raise WebhookSSRFError("webhook host resolves to a non-public address")
    port = parts.port or (443 if scheme == "https" else 80)
    try:
        ips = _resolve_ips(host, port)
    except (socket.gaierror, UnicodeError) as exc:
        raise WebhookSSRFError(f"webhook host does not resolve: {exc}") from exc
    if not ips:
        raise WebhookSSRFError("webhook host does not resolve")
    for ip_str in ips:
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise WebhookSSRFError(f"unparsable resolved address {ip_str!r}") from exc
        if (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or not ip.is_global
        ):
            raise WebhookSSRFError(f"webhook host resolves to a non-public address ({ip_str})")
    return host, ips


class _PinnedIPTransport(httpx.BaseTransport):
    """Connect to the validated IP while preserving Host + TLS SNI for the
    original hostname — defeats DNS rebinding between validation and connect."""

    def __init__(self, pinned_ip: str, inner: httpx.BaseTransport | None = None) -> None:
        self.pinned_ip = pinned_ip
        self.inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        original = request.url
        headers = httpx.Headers(request.headers)
        headers["host"] = str(original.host)
        extensions = dict(request.extensions)
        extensions["sni_hostname"] = original.host
        pinned_url = original.copy_with(host=self.pinned_ip)
        pinned_request = httpx.Request(
            request.method,
            pinned_url,
            headers=headers,
            content=request.content,
            extensions=extensions,
        )
        return self.inner.handle_request(pinned_request)

    def close(self) -> None:
        self.inner.close()


def _send_once(
    url: str, body: bytes, headers: dict[str, str], timeout: float, pinned_ip: str | None = None
) -> int:
    """One POST attempt; returns the HTTP status. Patchable in tests.
    Redirects are never followed (an allowed host could redirect internal).
    When pinned_ip is given, the connection goes to that validated IP."""
    if pinned_ip:
        transport = _PinnedIPTransport(pinned_ip)
        with httpx.Client(transport=transport, timeout=timeout, follow_redirects=False) as client:
            response = client.post(url, content=body, headers=headers)
    else:
        response = httpx.post(
            url, content=body, headers=headers, timeout=timeout, follow_redirects=False
        )
    return int(response.status_code)


def dispatch_webhook(
    db: Session,
    settings: Settings,
    project: Project,
    recommendation: RecommendationRow,
    previous_action: str | None,
    *,
    now: datetime | None = None,
) -> Alert | None:
    """Persist + deliver a webhook alert event if this recommendation escalated.

    Returns the persisted Alert row (sent / failed / suppressed), or None when
    the recommendation is not an escalation or no webhook URL is configured.
    """
    if not settings.webhook_url or not is_escalation(previous_action, recommendation.action):
        return None
    now = now or datetime.now(UTC)
    dedupe_key = f"{project.id}:{recommendation.action}:{recommendation.severity}"
    payload = build_payload(project, recommendation)

    recent = (
        db.query(Alert)
        .filter_by(channel="webhook", dedupe_key=dedupe_key, status="sent")
        .order_by(Alert.id.desc())
        .first()
    )
    if recent is not None and recent.created_at is not None:
        created = recent.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        if settings.webhook_cooldown_seconds > 0 and (now - created).total_seconds() < (
            settings.webhook_cooldown_seconds
        ):
            suppressed = Alert(
                project_id=project.id,
                recommendation_id=recommendation.id,
                level=recommendation.severity,
                message=f"[webhook suppressed by cooldown] {payload['text']}",
                channel="webhook",
                status="suppressed",
                dedupe_key=dedupe_key,
                attempts=0,
                payload=payload,
            )
            db.add(suppressed)
            db.commit()
            return suppressed

    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if settings.webhook_signing_secret:
        headers["X-ModelDriftWatch-Signature"] = sign_body(body, settings.webhook_signing_secret)

    attempts = 0
    last_error: str | None = None
    delivered = False
    max_attempts = max(1, settings.webhook_max_retries)
    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        try:
            # Re-validate + re-pin on every attempt (DNS may have changed).
            # SSRF failures are terminal: never retry a blocked target.
            _host, pinned_ips = validate_and_pin_all(settings.webhook_url, settings)
        except WebhookSSRFError as exc:
            last_error = f"SSRF guard: {exc}"
            break
        for pinned_ip in pinned_ips:
            try:
                status = _send_once(
                    settings.webhook_url,
                    body,
                    headers,
                    settings.webhook_timeout_seconds,
                    pinned_ip=pinned_ip,
                )
                if 200 <= status < 300:
                    delivered = True
                    break
                last_error = f"webhook returned HTTP {status}"
            except Exception as exc:  # noqa: BLE001 - try next IP, persisted below
                last_error = f"{type(exc).__name__}: {exc}"
        if delivered:
            break
        if attempt < max_attempts and settings.webhook_retry_backoff_seconds > 0:
            time.sleep(settings.webhook_retry_backoff_seconds * (2 ** (attempt - 1)))

    event = Alert(
        project_id=project.id,
        recommendation_id=recommendation.id,
        level=recommendation.severity,
        message=payload["text"],
        channel="webhook",
        status="sent" if delivered else "failed",
        dedupe_key=dedupe_key,
        attempts=attempts,
        last_error=None if delivered else last_error,
        payload=payload,
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return event
