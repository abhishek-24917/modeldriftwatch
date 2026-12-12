"""River prequential (test-then-train) challenger.

Every labeled row is first predicted (honest prequential evaluation — the
model never sees the label before predicting), then learned on. Rolling
metrics are computed over the most recent ``window`` test-then-train
predictions, which is exactly the regime where an adaptive tree earns its
keep after concept drift. Numeric features only (categorical features arrive
one-hot encoded from the dataset assembly layer).
"""

from collections import deque
from typing import Any

import pandas as pd

from modeldriftwatch.app.adapters.river_adapter import make_online_model
from modeldriftwatch.app.services.performance.metrics import compute_metrics


class RiverChallenger:
    def __init__(self, task_type: str, features: list[str], window: int = 200) -> None:
        self.task_type = task_type
        self.features = list(features)
        self.window = window
        self.model: Any = make_online_model(task_type)
        self._seen = 0
        # (row_index, y_true, y_pred) for the rolling window.
        self.recent: deque[tuple[int, Any, Any]] = deque(maxlen=window)

    def learn_one(self, row: dict[str, Any], y: Any, index: int) -> Any:
        """Predict-then-learn on one row; returns the prequential prediction (or None)."""
        x = {f: float(row[f]) for f in self.features}
        prediction = self.model.predict_one(x) if self._seen > 0 else None
        if prediction is not None:
            self.recent.append((index, y, prediction))
        self.model.learn_one(x, y)
        self._seen += 1
        return prediction

    def rolling_metrics(self) -> dict[str, float | None]:
        if not self.recent:
            return {}
        y_true = [t[1] for t in self.recent]
        y_pred = [t[2] for t in self.recent]
        return compute_metrics(y_true, y_pred, task_type=self.task_type)

    def fit_frame(self, frame: pd.DataFrame, y: Any) -> None:
        y_list = list(y)
        for i, row in enumerate(frame.to_dict("records")):
            self.learn_one(row, y_list[i], i)
