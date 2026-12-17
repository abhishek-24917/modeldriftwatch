"""Synthetic electricity-consumption stream + drift scenarios (offline, seeded).

Ground truth is recorded in the injection log so detection quality can be
scored . Columns: timestamp, temperature, hour, dow,
consumption (target), prediction. The champion "model" predicts consumption
as 0.9*consumption + noise in the base regime; scenarios that change the
relationship (concept drift) break that predictor without moving inputs.

Scenarios:
- stationary: control, no injection.
- sudden_covariate: temperature mean +8 from midpoint.
- gradual_covariate: temperature mean ramps +8 over the second half.
- covariate_no_perf_loss: temperature shifts, consumption/prediction untouched
  (proves drift ≠ degradation: feature ADWIN fires, error ADWIN does not).
- concept_no_input_drift: temperature unchanged; consumption formula changes
  (seasonality flips sign) so predictions degrade with no input drift.
- outlier_burst: temperature outliers (×4) in a mid segment.
- quality_unit_change: temperature converted to °F in the second half.
- missing_spike: 30% of temperature missing in the second half.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SCENARIOS = [
    "stationary",
    "sudden_covariate",
    "gradual_covariate",
    "covariate_no_perf_loss",
    "concept_no_input_drift",
    "outlier_burst",
    "quality_unit_change",
    "missing_spike",
]


@dataclass(frozen=True)
class SimulationResult:
    frame: pd.DataFrame
    injections: list[dict[str, Any]]
    scenario: str
    seed: int


def generate_scenario(scenario: str, seed: int = 42, n_rows: int = 2000) -> SimulationResult:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {SCENARIOS}.")
    if n_rows < 100:
        raise ValueError("n_rows must be >= 100 for a meaningful simulation.")
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2023-01-01", periods=n_rows, freq="h")
    hour = timestamps.hour.to_numpy(dtype=float)
    dow = timestamps.dayofweek.to_numpy(dtype=float)
    t = np.arange(n_rows, dtype=float)

    # Daily seasonality only: an annual term would make the two halves of a
    # 2000-hour stream genuinely differ, breaking the no-input-drift control.
    season_temp = 15 + 10 * np.sin(2 * np.pi * (hour - 14) / 24)
    temperature = season_temp + rng.normal(0, 2, n_rows)

    def formula(temp: np.ndarray, flip: bool = False, sl: slice = slice(None)) -> np.ndarray:
        daily = np.sin(2 * np.pi * (hour[sl] - 9) / 24)
        weekly = np.where(dow[sl] >= 5, -8.0, 4.0)
        return np.asarray(
            120 + (-15 if flip else 15) * daily + weekly + 0.5 * t[sl] / 1000 + 0.3 * (temp - 15),
            dtype=float,
        )

    def consumption(temp: np.ndarray, flip: bool = False, sl: slice = slice(None)) -> np.ndarray:
        return np.asarray(formula(temp, flip, sl) + rng.normal(0, 3, len(temp)), dtype=float)

    target = consumption(temperature)
    # Champion predictor knows the base formula (small noise) in the base regime.
    prediction = formula(temperature) + rng.normal(0, 1, n_rows)

    injections: list[dict[str, Any]] = []
    mid = n_rows // 2
    if scenario == "sudden_covariate":
        temperature[mid:] += 8.0
        injections.append(
            {"index": mid, "type": "sudden_covariate_shift", "detail": "temperature mean +8°C"}
        )
    elif scenario == "gradual_covariate":
        ramp = np.linspace(0, 8, n_rows - mid)
        temperature[mid:] += ramp
        injections.append(
            {
                "index": mid,
                "type": "gradual_covariate_shift",
                "detail": "temperature ramps +8°C over second half",
            }
        )
    elif scenario == "covariate_no_perf_loss":
        temperature[mid:] += 8.0
        injections.append(
            {
                "index": mid,
                "type": "covariate_shift_without_perf_loss",
                "detail": "temperature +8°C; consumption & predictor unchanged",
            }
        )
    elif scenario == "concept_no_input_drift":
        target[mid:] = consumption(temperature[mid:], flip=True, sl=slice(mid, None))
        # Predictor keeps the OLD relationship (pre-flip formula).
        prediction[mid:] = formula(temperature[mid:], flip=False, sl=slice(mid, None)) + rng.normal(
            0, 1, n_rows - mid
        )
        injections.append(
            {
                "index": mid,
                "type": "concept_shift_no_input_drift",
                "detail": "daily seasonality sign flipped; predictor uses old formula",
            }
        )
    elif scenario == "outlier_burst":
        start, end = mid, mid + n_rows // 10
        temperature[start:end] *= 4.0
        injections.append(
            {
                "index": start,
                "type": "outlier_burst",
                "detail": f"temperature x4 for rows {start}..{end}",
            }
        )
    elif scenario == "quality_unit_change":
        temperature[mid:] = temperature[mid:] * 1.8 + 32.0
        injections.append(
            {"index": mid, "type": "quality_unit_change", "detail": "temperature converted °C→°F"}
        )
    elif scenario == "missing_spike":
        mask = rng.random(n_rows - mid) < 0.3
        idx = np.arange(mid, n_rows)[mask]
        temperature[idx] = np.nan
        injections.append(
            {
                "index": mid,
                "type": "missing_spike",
                "detail": "30% of temperature missing after midpoint",
            }
        )

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature": temperature,
            "hour": hour,
            "dow": dow,
            "consumption": target,
            "prediction": prediction,
        }
    )
    return SimulationResult(frame=frame, injections=injections, scenario=scenario, seed=seed)
