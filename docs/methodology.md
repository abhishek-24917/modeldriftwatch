# ModelDriftWatch Methodology

> Every section below describes implemented behavior. Every number the UI shows must
> be traceable to a definition below. Thresholds are configurable and recorded per
> run (`config_snapshot`).

## The four signals (never conflated)

1. **Data/covariate drift** — did inputs change vs the reference?
2. **Prediction drift** — did model outputs change?
3. **Concept drift** — did the input→target relationship change? (provable only with
   labels; hinted by error-stream detectors)
4. **Measured performance degradation** — did the model actually get worse? (only with
   delayed ground-truth labels)

Data drift does **not** imply accuracy loss; accuracy can fall with no input drift
(pure concept drift). Without labels the system says "insufficient labels" — it never
guesses degradation.

## 1. Numerical features ✅

- **Test:** two-sample Kolmogorov–Smirnov (`scipy.stats.ks_2samp`) — statistic D, p-value.
- **PSI:** 10 quantile bins computed on the **reference** (cached; first/last bins
  open-ended so out-of-range values are counted, not dropped). Empty bins smoothed
  with ε=1e-4 (then renormalized). `PSI = Σ (cur% − ref%) · ln(cur% / ref%)`.
  Thresholds: `<0.1` none, `0.1–0.25` moderate, `>0.25` high (configurable).
- **Effect size:** Wasserstein-1 distance normalized by reference std
  (`wasserstein_distance(ref, cur) / std(ref)`).
- **Dual gate (the key design decision):** a feature is `drifted` only if
  **statistically significant** (Benjamini–Hochberg-adjusted p < α, default 0.05)
  **AND practically meaningful** (PSI ≥ `min_psi`=0.1 **or** normalized
  Wasserstein ≥ `min_effect`=0.2). Rationale: at large n, KS flags trivial shifts;
  significance alone is not drift worth acting on. Both gates and thresholds are
  shown in the UI and stored per run.
- **Multiple testing:** Benjamini–Hochberg FDR correction across features per run
  (Benjamini & Hochberg 1995); raw and adjusted p-values both stored. NaNs are
  excluded from the family size.
- **Sample-size safeguard:** batches with `< min_batch_size` (default 200) rows are
  flagged `low_confidence`; downstream alerting must not fire CRITICAL on them.
- **Severity:** `high` if drifted and (PSI ≥ 0.25 or effect ≥ 0.5); `moderate` if
  drifted and PSI ≥ 0.1; `low` if effect-only drift, or a meaningful-magnitude but
  insignificant shift; else `none`.
- **Dataset-level:** `dataset_drift` when the drifted-feature share ≥
  `dataset_drift_share` (default 0.5). An importance-weighted share is also reported
  (feature importances computed at reference registration).

Known limitation: KS is sensitive to sample size (hence the gate) and to ties in
discrete data; PSI depends on bin count (10 by default, matching common practice).

## 2. Categorical features ✅

- Chi-square test of homogeneity (`scipy.stats.chi2_contingency`, no Yates correction)
  on the 2×k reference/current count table.
- Rare reference categories (share < 1%) and unseen current categories are merged
  into `__other__` before testing.
- PSI over category proportions (same ε-smoothed definition).
- **Unseen-category rate** = share of non-missing current rows whose category never
  appears in the reference.
- Effect size: Cramér's V = √(χ²/n) for the 2×k table. Same dual gate as numerical.
- Missing values are excluded here; missing-rate changes are quality findings (§3).

## 3. Data-quality checks ✅ (separate from drift)

Per batch: schema mismatch (missing/extra columns, dtype changes), missing-rate
change (|Δ| > 5pts), out-of-range share (outside reference min/max **and** outside
the 0.5–99.5 percentile envelope; finding when envelope share > 5%), constant-column
detection (current constant while reference varied), duplicate-row rate change.
A unit change (°C→°F) shows up here (out-of-range) and as drift — never as
"concept drift". Quality breaks route to `INVESTIGATE` (fix pipeline), not retrain.

## 4. Multivariate / unusual observations ✅

Isolation Forest trained once per model version on reference numerics; per-batch
anomaly rate vs the 1st-percentile-of-reference-scores threshold, binomial test;
per-feature z-score attribution for top anomalous rows. Catches joint shifts that
per-feature tests miss.

## 5. Prediction & label drift ✅ (same machinery)

The §1/§2 tests run on the prediction column (regression) or predicted-class
distribution + mean predicted probability (classification) as a **separate** run,
so prediction drift is never merged into the data-drift signal. Label drift likewise
when labels exist.

## 6. Streaming detection ✅

Per-feature ADWIN (adaptive window, no fixed reference — contrast with §1's fixed
reference window tests; both are shown and explained in the UI) and error-stream
detectors (ADWIN + DDM/EDDM/HDDM) on delayed labels for the concept-drift signal.
Events stream to the frontend over SSE. Two row sources feed the same detectors:
the labeled simulator (`source: "simulator"`, demo schema) and real-row ingestion
(`source: "ingestion"` — rows pushed via `POST /stream/rows` are validated against
the model feature_schema and processed in arrival order; API key required).

## 7. Performance monitoring ✅

Delayed labels joined by `row_key`; label coverage/delay tracked. Regression:
MAE/RMSE/MAPE/sMAPE/R²; binary: accuracy/precision/recall/F1/ROC-AUC/log-loss/Brier;
multiclass: accuracy/macro-F1/log-loss. Before/after comparison with bootstrap CIs
and a significance check → "degraded / no significant change / insufficient labels".

## 8. Challengers ✅

Frozen champion vs River prequential challenger vs LightGBM sliding-window
challenger; beating the champion by a margin on enough labels is RETRAIN evidence
(naming which strategy). Never auto-promoted.

## Recommendation engine ✅

Ordered, unit-tested rules over all four signals + quality + streaming events +
challenger results → action / severity / confidence / evidence / "why not" notes.
Decision table (ordered rules R1–R11, implemented in `modeldriftwatch/app/services/recommend/rules.py`):
low-confidence → MONITOR; challenger beats champion → RETRAIN; critical quality break →
INVESTIGATE; drift+degradation → RETRAIN (two-tier: R4a when a challenger has beaten the
champion, R4b unvalidated otherwise — evidence states which, and R4b copy recommends a
challenger run before promotion); degradation without drift → INVESTIGATE;
pipeline quality break → INVESTIGATE; error-stream hint → INVESTIGATE; minor low-importance
drift → MONITOR; drift without labels → COLLECT_LABELS (+INVESTIGATE); drift with OK
performance → MONITOR; otherwise NO_ACTION.

## Measured benchmark results (`make benchmark`, rerun 2026-12-12)

Harness: `benchmarks/run_benchmarks.py` — 8 scenarios × 30 seeds × 2,000 rows
(stationary × 100 seeds for false-alarm estimation; 310 runs per detector).
Detectors: batch dual-gate (200-row windows vs 500-row reference), ADWIN on
temperature, error-stream ADWIN, Isolation Forest anomaly rate (200-row windows).
Full per-run data: `benchmarks/results/results.csv` / `summary.json`
(includes Wilson 95% CIs and per-scenario aggregates).

| Detector | Detection rate (applicable, 95% CI) | Mean delay (rows) | Stationary FA (95% CI) |
|---|---|---|---|
| Batch KS+PSI dual-gate | 83.3% [77.2, 88.1] (150/180) | 149 | 0% [0, 3.7] (0/100) |
| ADWIN (temperature) | 83.3% [77.2, 88.1] (150/180) | 98 | 0% [0, 3.7] (0/100) |
| Error-stream ADWIN | 100% [88.6, 100] (30/30, concept scenario) | 23 | 0% [0, 3.7] (0/100) |
| Isolation Forest rate | 80.6% [74.2, 85.7] (145/180) | 177 | 1% [0.2, 5.4] (1/100) |

Per-scenario detection rates (batch / ADWIN-temp / error-ADWIN / IsolationForest):

| Scenario | Batch | ADWIN | Error-ADWIN | IsoForest |
|---|---|---|---|---|
| stationary | — | — | — | — (FA 1%) |
| sudden_covariate | 1.00 | 1.00 | 0.00 | 0.97 |
| gradual_covariate | 1.00 | 1.00 | 0.00 | 0.97 |
| covariate_no_perf_loss | 1.00 | 1.00 | 0.00 | 0.97 |
| concept_no_input_drift | 0.00 | 0.00 | 1.00 | 0.00 |
| outlier_burst | 1.00 | 1.00 | 0.00 | 0.97 |
| quality_unit_change | 1.00 | 1.00 | 0.00 | 0.97 |
| missing_spike | 0.00 | 0.00 | 0.00 | 0.00 |

Reading the results honestly:

- **Sudden shifts** (covariate, unit change, outlier burst, covariate-without-
  perf-loss): ADWIN detects in ~23 rows typically; batch in 100 rows (window
  granularity); Isolation Forest usually in 100 rows. Error ADWIN correctly
  stays silent — including on `covariate_no_perf_loss`, proving drift ≠ degradation.
- **Concept drift with no input drift**: only the error detector fires (23 rows,
  30/30 seeds); input detectors correctly stay silent.
- **Gradual drift** is slowest everywhere (see summary.json per-scenario delays).
- **Missing spike is missed by every value-based detector** (0/30): KS/PSI/ADWIN
  drop or skip NaNs, so a 30% missing-rate break is invisible to them. This is
  exactly why §3 quality checks exist — `missing_rate_change` catches it at batch
  level. Documented limitation, not hidden.
- **Isolation Forest** at proper n: stationary false-alarm 1% [0.2, 5.4] (1/100) —
  the earlier 20% figure was a 1/5 small-sample artifact. Still treat IF as a
  corroborating multivariate signal, never a sole trigger.
- Batch feature identification was perfect where it fired (precision/recall 1.0
  on temperature-only monitoring; Isolation Forest 0.987).

## Verification

- Known-answer tests: identical → PSI≈0, KS≡0; hand-computed PSI;
  KS vs `scipy.stats.ks_2samp`; BH vs manual reference values.
- Gate test: a 0.05σ shift at n=50,000 is significant but **not** drifted.
- False-positive test: stationary simulations keep dataset false-alarm rate < 5%.
- Cross-check: our KS p-values agree with Evidently 0.7.23 `DataDriftPreset`
  (`ValueDrift`, K-S p_value) to relative tolerance 1e-3 — independent implementation.
- Walkthrough: `notebooks/01_stats_walkthrough.ipynb` (executed; outputs recorded).
