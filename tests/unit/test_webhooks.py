"""Webhook alerts: escalation gate, HMAC signing, retries, cooldown (mocked sender)."""

import hashlib
import hmac
import json

import pytest
from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Alert, Base, Project
from modeldriftwatch.app.db.models import Recommendation as RecommendationRow
from modeldriftwatch.app.services.alerts.webhook import (
    WebhookSSRFError,
    build_payload,
    dispatch_webhook,
    is_escalation,
    sign_body,
    validate_webhook_url,
)


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Stub DNS to a public IP so dispatch tests pass the SSRF guard."""
    monkeypatch.setattr(
        "modeldriftwatch.app.services.alerts.webhook._resolve_ips",
        lambda host, port: ["93.184.216.34"],
    )


def test_escalation_matrix() -> None:
    assert is_escalation(None, "RETRAIN") is True
    assert is_escalation("NO_ACTION", "INVESTIGATE") is True
    assert is_escalation("INVESTIGATE", "RETRAIN") is True
    assert is_escalation("RETRAIN", "INVESTIGATE") is False  # de-escalation
    assert is_escalation("INVESTIGATE", "INVESTIGATE") is False  # same state
    assert is_escalation("NO_ACTION", "COLLECT_LABELS") is False
    assert is_escalation("NO_ACTION", "NO_ACTION") is False


def test_payload_is_slack_compatible_and_signed() -> None:
    project = Project(id=7, name="churn", task_type="binary")
    rec = RecommendationRow(
        id=3,
        project_id=7,
        action="RETRAIN",
        severity="CRITICAL",
        confidence=0.9,
        summary="accuracy dropped",
        evidence=["mae up"],
    )
    payload = build_payload(project, rec)
    assert "text" in payload and "churn" in payload["text"] and "RETRAIN" in payload["text"]
    body = json.dumps(payload).encode()
    expected = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert sign_body(body, "s3cret") == expected


@pytest.fixture()
def db_session(tmp_path) -> object:  # type: ignore[no-untyped-def]
    from modeldriftwatch.app.db.session import make_engine, make_session_factory

    engine = make_engine(Settings(database_url=f"sqlite:///{tmp_path / 'w.db'}"))
    Base.metadata.create_all(engine)
    factory = make_session_factory(engine)
    session = factory()
    yield session
    session.close()
    engine.dispose()


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "webhook_url": "https://hooks.example.test/alert",
        "webhook_signing_secret": "s3cret",
        "webhook_cooldown_seconds": 3600,
        "webhook_timeout_seconds": 1.0,
        "webhook_max_retries": 3,
        "webhook_retry_backoff_seconds": 0,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _project_and_rec(
    session, action: str = "RETRAIN", name: str = "p1"
) -> tuple[Project, RecommendationRow]:  # type: ignore[no-untyped-def]
    project = Project(name=name, task_type="regression")
    session.add(project)
    session.flush()
    rec = RecommendationRow(
        project_id=project.id,
        action=action,
        severity="CRITICAL",
        confidence=0.8,
        summary="bad",
        evidence=[],
    )
    session.add(rec)
    session.commit()
    session.refresh(rec)
    return project, rec


def test_dispatch_sends_signed_payload_and_persists(db_session, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[bytes, dict[str, str]]] = []

    def fake_send(
        url: str, body: bytes, headers: dict[str, str], timeout: float, **_kw: object
    ) -> int:
        calls.append((body, headers))
        return 200

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._send_once", fake_send)
    project, rec = _project_and_rec(db_session)
    event = dispatch_webhook(db_session, _settings(), project, rec, "NO_ACTION")
    assert event is not None and event.status == "sent" and event.attempts == 1
    body, headers = calls[0]
    assert headers["X-ModelDriftWatch-Signature"] == sign_body(body, "s3cret")
    assert json.loads(body)["action"] == "RETRAIN"


def test_dispatch_suppressed_inside_cooldown(db_session, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls = {"n": 0}

    def fake_send(
        url: str, body: bytes, headers: dict[str, str], timeout: float, **_kw: object
    ) -> int:
        calls["n"] += 1
        return 200

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._send_once", fake_send)
    project, rec = _project_and_rec(db_session)
    first = dispatch_webhook(db_session, _settings(), project, rec, "NO_ACTION")
    assert first is not None and first.status == "sent"
    # Same action+severity again inside the cooldown window -> suppressed, no re-send.
    second = dispatch_webhook(db_session, _settings(), project, rec, "INVESTIGATE")
    third = dispatch_webhook(db_session, _settings(), project, rec, "NO_ACTION")
    assert second is not None and second.status == "suppressed"
    assert third is not None and third.status == "suppressed"
    assert calls["n"] == 1
    suppressed = db_session.query(Alert).filter_by(status="suppressed").all()
    assert len(suppressed) == 2


def test_dispatch_retries_then_persists_failure(db_session, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    attempts = {"n": 0}

    def flaky(url: str, body: bytes, headers: dict[str, str], timeout: float, **_kw: object) -> int:
        attempts["n"] += 1
        raise RuntimeError("connection reset")

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._send_once", flaky)
    project, rec = _project_and_rec(db_session)
    event = dispatch_webhook(db_session, _settings(webhook_max_retries=3), project, rec, None)
    assert event is not None and event.status == "failed" and event.attempts == 3
    assert attempts["n"] == 3
    assert "connection reset" in (event.last_error or "")


def test_dispatch_noop_without_escalation_or_url(db_session) -> None:  # type: ignore[no-untyped-def]
    project, rec = _project_and_rec(db_session, action="MONITOR")
    assert dispatch_webhook(db_session, _settings(), project, rec, "NO_ACTION") is None
    assert db_session.query(Alert).filter_by(channel="webhook").count() == 0
    project2, rec2 = _project_and_rec(db_session, name="p2")
    assert dispatch_webhook(db_session, _settings(webhook_url=""), project2, rec2, None) is None


def test_ssrf_guard_rejects_non_public_targets(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    settings = _settings()
    # http rejected by default; credentials in URL rejected.
    with pytest.raises(WebhookSSRFError):
        validate_webhook_url("http://hooks.example.test/x", settings)
    with pytest.raises(WebhookSSRFError):
        validate_webhook_url("https://user:pass@hooks.example.test/x", settings)
    # Loopback / private / link-local (cloud metadata) resolutions rejected.
    for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "fe80::1"):
        monkeypatch.setattr(
            "modeldriftwatch.app.services.alerts.webhook._resolve_ips",
            lambda host, port, ip=ip: [ip],
        )
        with pytest.raises(WebhookSSRFError):
            validate_webhook_url("https://hooks.example.test/x", settings)
    # localhost name rejected without DNS.
    monkeypatch.setattr(
        "modeldriftwatch.app.services.alerts.webhook._resolve_ips",
        lambda host, port: ["93.184.216.34"],
    )
    with pytest.raises(WebhookSSRFError):
        validate_webhook_url("https://localhost/x", settings)

    # DNS failure fails closed.
    def _boom(host: str, port: int) -> list[str]:
        import socket

        raise socket.gaierror("nxdomain")

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._resolve_ips", _boom)
    with pytest.raises(WebhookSSRFError):
        validate_webhook_url("https://hooks.example.test/x", settings)
    # Opt-ins relax explicitly.
    relaxed = _settings(webhook_allow_http=True, webhook_allow_private=True)
    assert validate_webhook_url("http://localhost:9000/x", relaxed) == "localhost"


def test_dispatch_blocked_by_ssrf_guard_persists_failed(db_session, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        "modeldriftwatch.app.services.alerts.webhook._resolve_ips",
        lambda host, port: ["169.254.169.254"],
    )
    called = {"n": 0}

    def fake_send(
        url: str, body: bytes, headers: dict[str, str], timeout: float, **_kw: object
    ) -> int:
        called["n"] += 1
        return 200

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._send_once", fake_send)
    project, rec = _project_and_rec(db_session)
    event = dispatch_webhook(db_session, _settings(), project, rec, None)
    # SSRF failures are terminal: exactly one validation, no send retries.
    assert event is not None and event.status == "failed" and event.attempts == 1
    assert "SSRF guard" in (event.last_error or "")
    assert "non-public address" in (event.last_error or "")
    assert called["n"] == 0


def test_dispatch_tries_each_validated_ip_in_order(db_session, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        "modeldriftwatch.app.services.alerts.webhook._resolve_ips",
        lambda host, port: ["93.184.216.34", "1.1.1.1"],
    )
    calls: list[str | None] = []

    def flaky_first(
        url: str, body: bytes, headers: dict[str, str], timeout: float, **kw: object
    ) -> int:
        calls.append(kw.get("pinned_ip"))  # type: ignore[arg-type]
        if kw.get("pinned_ip") == "93.184.216.34":
            raise RuntimeError("connection refused")
        return 200

    monkeypatch.setattr("modeldriftwatch.app.services.alerts.webhook._send_once", flaky_first)
    project, rec = _project_and_rec(db_session)
    event = dispatch_webhook(db_session, _settings(), project, rec, None)
    assert event is not None and event.status == "sent" and event.attempts == 1
    assert calls == ["93.184.216.34", "1.1.1.1"]


def test_pinned_ip_transport_preserves_host_and_sni() -> None:
    import httpx
    from modeldriftwatch.app.services.alerts.webhook import _PinnedIPTransport

    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url_host"] = request.url.host
        seen["host_header"] = request.headers.get("host")
        seen["sni"] = request.extensions.get("sni_hostname")
        return httpx.Response(200, json={"ok": True})

    transport = _PinnedIPTransport("93.184.216.34", inner=httpx.MockTransport(handler))
    with httpx.Client(transport=transport, follow_redirects=False) as client:
        resp = client.post("https://hooks.example.test/alert", content=b"{}")
    assert resp.status_code == 200
    assert seen["url_host"] == "93.184.216.34"
    assert seen["host_header"] == "hooks.example.test"
    assert seen["sni"] == "hooks.example.test"
