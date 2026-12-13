"""Synthetic concept-flip scenario: retrain-on-window vs frozen champion.

Companion to recovery_analysis.py (Elec2/INSECTS, where retraining on a
recent window did NOT beat the frozen model). Here the input distribution
is stationary by construction and only the concept flips abruptly:

- x1, x2 ~ N(0, 1) for every row (stable features, no covariate drift);
- before row 20,000: P(y=1) = sigmoid(3 * (x1 + x2));
- from row 20,000:    P(y=1) = sigmoid(-3 * (x1 + x2))  (sign-flipped concept).

A frozen model trained pre-shift is then systematically wrong post-shift,
while the delay-batched retrain-on-window recovery model re-learns the
flipped concept once post-shift labels arrive. Note: through the real
recommendation engine this stationary-feature scenario reaches R5
(INVESTIGATE) — degradation without dataset drift — not R4a; see
tests/integration/test_synthetic_controls.py (hand-built control).

Outputs: synthetic_recovery_results.json next to this script; per-batch
curve in synthetic_recovery.csv. Run: python docs/case-study/synthetic_recovery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from recovery_analysis import _recovery_curve  # noqa: E402

SHIFT_ROW = 20_000
N_ROWS = 40_000


def _synthetic_frame(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=N_ROWS)
    x2 = rng.normal(size=N_ROWS)
    signal = np.where(np.arange(N_ROWS) < SHIFT_ROW, 3.0, -3.0) * (x1 + x2)
    prob = 1.0 / (1.0 + np.exp(-signal))
    target = (rng.random(N_ROWS) < prob).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": target})


def main() -> None:
    frame = _synthetic_frame()
    curve = _recovery_curve(frame, ["x1", "x2"], train_rows=8_000, batch=1_000, delay=2)
    curve.to_csv(HERE / "synthetic_recovery.csv", index=False)

    pre = curve[curve["row_start"] < SHIFT_ROW]
    post = curve[curve["row_start"] >= SHIFT_ROW]
    summary = {
        "scenario": (
            "synthetic abrupt concept flip at row 20000 on stationary Gaussian features; "
            "P(y=1)=sigmoid(+3(x1+x2)) before, sigmoid(-3(x1+x2)) after"
        ),
        "pre_shift_mean_accuracy": {
            "frozen": float(pre["frozen_accuracy"].mean()),
            "recovery": float(pre["recovery_accuracy"].mean()),
        },
        "post_shift_mean_accuracy": {
            "frozen": float(post["frozen_accuracy"].mean()),
            "recovery": float(post["recovery_accuracy"].mean()),
        },
        "post_shift_last_accuracy": {
            "frozen": float(post["frozen_accuracy"].iloc[-1]),
            "recovery": float(post["recovery_accuracy"].iloc[-1]),
        },
        "post_shift_batches_recovery_beats_frozen": int(
            (post["recovery_accuracy"] > post["frozen_accuracy"]).sum()
        ),
        "post_shift_batches": int(len(post)),
    }
    (HERE / "synthetic_recovery_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
