"""Hand-built synthetic controls through the REAL recommendation engine.

These are not real data. They exist to pin, end to end (API -> drift run ->
labels -> challengers -> recommendation), which rule fires for two regimes:

A. Concept flip on stationary features (the docs/case-study synthetic
   recovery scenario): dataset drift cannot fire, performance collapses,
   so the engine must NOT say RETRAIN — it reaches R5 (INVESTIGATE).
B. Covariate drift AND concept flip, with a real framework challenger
   beating the frozen predictions: the only path that reaches R4a
   (RETRAIN, challenger-validated).
"""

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
        database_url=f"sqlite:///{tmp_path / 'controls.db'}",
        storage_dir=tmp_path / "storage",
        allow_model_upload=False,
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with TestClient(app) as c:
        yield c
    app.state.engine.dispose()


def _frame(
    rng: np.random.Generator, n: int, *, x1_shift: float, flipped: bool, key_prefix: str
) -> pd.DataFrame:
    x1 = rng.normal(size=n) + x1_shift
    x2 = rng.normal(size=n)
    signal = (-3.0 if flipped else 3.0) * (x1 + x2)
    prob = 1.0 / (1.0 + np.exp(-signal))
    target = (rng.random(n) < prob).astype(int)
    # Frozen champion: the pre-shift concept as a deterministic rule.
    prediction = ((x1 + x2) > 0).astype(int)
    return pd.DataFrame(
        {
            "row_key": [f"{key_prefix}-{i}" for i in range(n)],
            "x1": x1,
            "x2": x2,
            "prediction": prediction,
            "target": target,
        }
    )


def _project(client: TestClient, name: str) -> int:
    resp = client.post("/api/v1/projects", json={"name": name, "task_type": "binary"})
    assert resp.status_code == 201, resp.text
    return int(resp.json()["id"])


def _upload(client: TestClient, pid: int, path: str, frame: pd.DataFrame, name: str) -> dict:
    resp = client.post(
        f"/api/v1/projects/{pid}/{path}",
        files={"file": (name, frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _submit_labels(client: TestClient, pid: int, batch_id: int, frame: pd.DataFrame) -> None:
    labels = frame[["row_key", "target"]].rename(columns={"target": "label"})
    resp = client.post(
        f"/api/v1/projects/{pid}/performance/labels",
        data={"batch_id": str(batch_id)},
        files={"file": ("labels.csv", labels.to_csv(index=False).encode(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text


def test_concept_flip_only_reaches_r5_not_retrain(client: TestClient) -> None:
    """Stationary features + flipped concept: degradation without drift."""
    pid = _project(client, "control-concept-only")
    rng = np.random.default_rng(42)
    _upload(
        client,
        pid,
        "reference",
        _frame(rng, 2000, x1_shift=0.0, flipped=False, key_prefix="ref"),
        "ref.csv",
    )
    batch_frame = _frame(rng, 2000, x1_shift=0.0, flipped=True, key_prefix="b")
    batch = _upload(client, pid, "batches", batch_frame, "b.csv")
    assert batch["dataset_drift"] is False, batch
    _submit_labels(client, pid, int(batch["batch_id"]), batch_frame)

    evaluated = client.post(f"/api/v1/projects/{pid}/recommendation/evaluate")
    assert evaluated.status_code == 201, evaluated.text
    body = evaluated.json()
    assert body["action"] == "INVESTIGATE", body
    assert body["rule_id"] == "R5_degraded_no_drift", body
    assert body["action"] != "RETRAIN"


def test_covariate_plus_concept_with_challenger_reaches_r4a(client: TestClient) -> None:
    """Covariate drift + flipped concept + a real challenger beating the
    frozen predictions: the R4a (validated RETRAIN) path, end to end."""
    pid = _project(client, "control-r4a")
    rng = np.random.default_rng(7)
    _upload(
        client,
        pid,
        "reference",
        _frame(rng, 2000, x1_shift=0.0, flipped=False, key_prefix="ref"),
        "ref.csv",
    )
    batch_frame = _frame(rng, 2000, x1_shift=2.5, flipped=True, key_prefix="b")
    batch = _upload(client, pid, "batches", batch_frame, "b.csv")
    assert batch["dataset_drift"] is True, batch
    _submit_labels(client, pid, int(batch["batch_id"]), batch_frame)

    run = client.post(f"/api/v1/projects/{pid}/challengers/run", json={"window_rows": 2000})
    assert run.status_code == 201, run.text
    by_type = {c["type"]: c for c in run.json()["challengers"]}
    assert any(c["beats_champion"] for c in by_type.values()), by_type

    evaluated = client.post(f"/api/v1/projects/{pid}/recommendation/evaluate")
    assert evaluated.status_code == 201, evaluated.text
    body = evaluated.json()
    assert body["action"] == "RETRAIN", body
    assert body["rule_id"] == "R4a_drift_degraded_challenger_validated", body
    assert any("R4a (validated)" in e for e in body["evidence"]), body["evidence"]
