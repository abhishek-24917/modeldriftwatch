"""Recommendation auto-evaluation on batch upload + alerts ."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from modeldriftwatch.app.config import Settings
from modeldriftwatch.app.db.models import Base
from modeldriftwatch.app.main import create_app


@pytest.fixture()
def client(tmp_path) -> Iterator[TestClient]:  # type: ignore[no-untyped-def]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'rec.db'}",
        storage_dir=tmp_path / "storage",
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        yield c
    app.state.engine.dispose()


def _frame(
    rng: np.random.Generator, n: int = 800, temp_shift: float = 0.0, pred_bias: float = 0.0
) -> pd.DataFrame:
    temperature = rng.normal(20 + temp_shift, 3, n)
    return pd.DataFrame(
        {
            "row_key": [f"r{i}" for i in range(n)],
            "temperature": temperature,
            "prediction": temperature * 0.5 + 1.0 + pred_bias,
            "target": temperature * 0.5 + 1.0 + rng.normal(0, 0.2, n),
        }
    )


def test_drift_without_labels_recommends_collect_labels(client: TestClient) -> None:
    pid = client.post(
        "/api/v1/projects", json={"name": "rec-project", "task_type": "regression"}
    ).json()["id"]
    rng = np.random.default_rng(0)
    ref = client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("ref.csv", _frame(rng).to_csv(index=False).encode(), "text/csv")},
    )
    assert ref.status_code == 201, ref.text

    batch = client.post(
        f"/api/v1/projects/{pid}/batches",
        files={
            "file": ("b.csv", _frame(rng, temp_shift=8.0).to_csv(index=False).encode(), "text/csv")
        },
    )
    assert batch.status_code == 201, batch.text

    latest = client.get(f"/api/v1/projects/{pid}/recommendation/latest")
    assert latest.status_code == 200, latest.text
    body = latest.json()
    assert body is not None
    assert body["action"] == "COLLECT_LABELS", body
    assert body["secondary_actions"] == ["INVESTIGATE"]
    assert body["evidence"] and body["why_not"]
    assert 0 < body["confidence"] <= 0.98

    alerts = client.get(f"/api/v1/projects/{pid}/alerts").json()
    assert alerts and alerts[0]["level"] == body["severity"]
    ack = client.post(f"/api/v1/projects/{pid}/alerts/{alerts[0]['id']}/acknowledge")
    assert ack.status_code == 200 and ack.json()["acknowledged"] is True


def test_degraded_with_labels_recommends_retrain(client: TestClient) -> None:
    pid = client.post(
        "/api/v1/projects", json={"name": "rec-retrain", "task_type": "regression"}
    ).json()["id"]
    rng = np.random.default_rng(1)
    ref_frame = _frame(rng)
    ref = client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("ref.csv", ref_frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert ref.status_code == 201, ref.text

    biased = _frame(rng, temp_shift=8.0, pred_bias=6.0)
    batch = client.post(
        f"/api/v1/projects/{pid}/batches",
        files={"file": ("b.csv", biased.to_csv(index=False).encode(), "text/csv")},
    )
    assert batch.status_code == 201, batch.text
    batch_id = batch.json()["batch_id"]

    labels = pd.DataFrame({"row_key": biased["row_key"], "label": biased["target"].round(6)})
    submitted = client.post(
        f"/api/v1/projects/{pid}/performance/labels",
        data={"batch_id": str(batch_id)},
        files={"file": ("labels.csv", labels.to_csv(index=False).encode(), "text/csv")},
    )
    assert submitted.status_code == 201, submitted.text

    evaluated = client.post(f"/api/v1/projects/{pid}/recommendation/evaluate")
    assert evaluated.status_code == 201, evaluated.text
    body = evaluated.json()
    assert body["action"] == "RETRAIN", body
    assert body["rule_id"] == "R4b_drift_degraded_unvalidated"
    assert any("rmse" in e.lower() for e in body["evidence"])


def test_stationary_batch_no_action(client: TestClient) -> None:
    pid = client.post(
        "/api/v1/projects", json={"name": "rec-quiet", "task_type": "regression"}
    ).json()["id"]
    rng = np.random.default_rng(2)
    frame = _frame(rng)
    client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("ref.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    client.post(
        f"/api/v1/projects/{pid}/batches",
        files={"file": ("b.csv", _frame(rng).to_csv(index=False).encode(), "text/csv")},
    )
    latest = client.get(f"/api/v1/projects/{pid}/recommendation/latest").json()
    assert latest["action"] == "NO_ACTION", latest
    alerts = client.get(f"/api/v1/projects/{pid}/alerts").json()
    assert alerts == []


def test_delayed_labels_fallback_reaches_retrain(client: TestClient) -> None:
    """newest batch unlabeled (delayed labels) must not hide measured
    degradation from the most recent labeled batch."""
    pid = client.post(
        "/api/v1/projects", json={"name": "rec-delayed", "task_type": "regression"}
    ).json()["id"]
    rng = np.random.default_rng(7)
    client.post(
        f"/api/v1/projects/{pid}/reference",
        files={"file": ("ref.csv", _frame(rng).to_csv(index=False).encode(), "text/csv")},
    )
    # Batch 1: shifted + biased predictions; labels prove degradation.
    degraded = _frame(rng, temp_shift=8.0, pred_bias=6.0)
    b1 = client.post(
        f"/api/v1/projects/{pid}/batches",
        files={"file": ("b1.csv", degraded.to_csv(index=False).encode(), "text/csv")},
    ).json()
    labels = degraded[["row_key", "target"]].rename(columns={"target": "label"})
    submitted = client.post(
        f"/api/v1/projects/{pid}/performance/labels",
        files={"file": ("labels.csv", labels.to_csv(index=False).encode(), "text/csv")},
        data={"batch_id": str(b1["batch_id"])},
    )
    assert submitted.status_code == 201, submitted.text
    # Batch 2: same shift, labels not arrived yet (delayed-label lag).
    b2 = client.post(
        f"/api/v1/projects/{pid}/batches",
        files={
            "file": ("b2.csv", _frame(rng, temp_shift=8.0).to_csv(index=False).encode(), "text/csv")
        },
    ).json()
    assert b2["dataset_drift"] is True

    evaluated = client.post(f"/api/v1/projects/{pid}/recommendation/evaluate")
    assert evaluated.status_code == 201, evaluated.text
    body = evaluated.json()
    assert body["action"] == "RETRAIN", body
    assert body["rule_id"] == "R4b_drift_degraded_unvalidated"
    assert any("delayed labels" in e.lower() for e in body["evidence"]), body["evidence"]
