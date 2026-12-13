# Case study: the Elec2 electricity stream (real data, measured)

Every number below comes from a run of [`docs/case-study/run_case_study.py`](case-study/run_case_study.py),
most recently re-run on 2026-12-12 after the issue-#10 fixes (see finding 2).
The original 2026-12-11 run is preserved in git history. Raw outputs: [`results.csv`](case-study/results.csv),
[`results.json`](case-study/results.json),
[`figures/accuracy_over_time.html`](case-study/figures/accuracy_over_time.html),
[`figures/drift_signals.html`](case-study/figures/drift_signals.html).
Notebook: [`case_study.ipynb`](case-study/case_study.ipynb).

## Setup

- **Dataset:** Elec2 / Electricity (NSW market), via the River distribution
  (`https://maxhalford.github.io/files/datasets/electricity.zip`); 45,312 rows,
  7 numeric features, binary target (UP/DOWN). This stream is documented in
  the literature as exhibiting concept drift over time.
- **Baseline:** `HistGradientBoostingClassifier` (sklearn, seed 42) trained on
  the first 10,000 rows and frozen. Accuracy on its own training window: **0.9009**.
- **Streaming:** the remaining 35,312 rows in 36 batches of 1,000 were scored by
  the frozen model and logged through ModelDriftWatch (client SDK →
  TestClient). Labels were submitted **two batches late** (delayed ground truth).
- **Signals recorded per batch:** dataset drift + drifted-feature share
  (batch dual-gate: KS/chi² + PSI + BH + effect-size gate), prediction drift
  (same tests on the prediction column), measured accuracy (only after labels),
  and the recommendation-engine action after each label arrival.

## What happened (measured)

| Quantity | Value |
| --- | --- |
| Batches streamed | 36 |
| Batches with dataset drift | 29 / 36 (first at batch 7, row 17,000) |
| Batches with prediction drift | 26 / 36 (first at batch 3, row 13,000) |
| First labeled accuracy | 0.905 |
| Minimum labeled accuracy | 0.549 (batch 24, row 34,000) |
| Last labeled accuracy | 0.807 |
| Recommendation after labels | RETRAIN 28, MONITOR 3, INVESTIGATE 3 (of 34 evaluations; first RETRAIN at batch 7) |

## Findings, including the surprises

1. **Prediction drift fired before dataset drift** (batch 3 vs batch 7) and in
   batches where dataset drift did not fire. On this stream the model's output
   distribution moves earlier than the input gate's — the two signals are not
   redundant, which is exactly why they are reported separately.
2. **Measured degradation was real and large** — accuracy fell from 0.905 to a
   minimum of 0.549 — and after two fixes (below) the recommendation escalates
   to **RETRAIN in 28 of 34** post-label evaluations (first at batch 7).
   The original run never escalated, and investigating why (issue #10) found
   two masking bugs, neither of them the RETRAIN threshold itself:
   (a) evaluation always targeted the newest batch, whose labels had not yet
   arrived under the 2-batch delay, so measured performance read
   "unavailable" — the engine now falls back to the most recent *labeled*
   batch and says so in its evidence;
   (b) data-quality schema checks treated the legitimately-absent `target`
   column (and `row_key` envelope) as a critical pipeline break, so rule R3
   pre-empted R4 on every batch — quality checks now apply to feature columns
   only. The bootstrap evidence at the worst batch: F1 −0.87 (95% CI
   [−0.886, −0.852]) on 1,000 labeled rows.
3. **Drift without (immediate) degradation also occurred:** early batches show
   drifted-feature share 0.286 with accuracy still 0.905 — input movement that
   had not hurt the frozen model. Drift ≠ degradation, in the data.
4. Accuracy recovered partially by the end (0.807 on the last labeled batch)
   while dataset drift kept firing (drifted share 0.714). A frozen model on a
   non-stationary stream does not degrade monotonically.

## Reruns: Elec2 under different seeds/delays (2026-12-12)

`run_case_study.py --seed/--delay/--out-dir` (`docs/case-study/reruns/`):

| Config | Dataset drift | Prediction drift | Accuracy first → min → last | Recommendations |
| --- | --- | --- | --- | --- |
| seed 42, delay 2 (main run) | 29/36 | 26/36 | 0.905 → 0.549 → 0.807 | RETRAIN 28, MONITOR 3, INVESTIGATE 3 |
| seed 7, delay 5 | 29/36 | 26/36 | 0.905 → 0.549 → 0.851 | RETRAIN 28, MONITOR 2, INVESTIGATE 1 (+5 pending) |
| seed 123, delay 0 | 29/36 | 26/36 | 0.905 → 0.549 → 0.804 | RETRAIN 28, MONITOR 3, INVESTIGATE 5 |

Honest notes: the model seed changed nothing measurable (HistGradientBoosting
is deterministic at this scale — train accuracy identical at 0.9009), so seed
is not a meaningful variation axis here. Delay shifts *when* labels land
(last-labeled accuracy and the pending count), but drift detection and the
RETRAIN outcome are delay-insensitive in this stream because the delayed-label
fallback evaluates the most recent labeled batch.

## Second dataset: INSECTS abrupt (multiclass, known changepoints)

Protocol mirrors Elec2 (`docs/case-study/run_insects.py`): INSECTS
abrupt_balanced (52,848 rows, 33 features, 6 balanced classes; Zenodo
10.5281/zenodo.18621582), frozen HistGradientBoosting on the first 8,000 rows
(train accuracy 0.9999), then 45 batches of 1,000 with 2-batch label delay.
Literature-reported abrupt changepoints: 14,352 / 19,500 / 33,240 / 38,682 /
39,510. Raw outputs: `docs/case-study/insects/`.

Measured: dataset drift 30/45 batches, prediction drift 39/45, accuracy
0.786 (first labeled) → **0.101 mean in the segment after the first
changepoint** (min batch 0.076) → 0.782 last; recommendations RETRAIN 30,
INVESTIGATE 13. Findings:

- **Collapse is detected within one batch:** the batch containing changepoint
  14,352 already shows prediction drift with accuracy halved (0.53, mixed
  pre/post batch); the next batch (row 15,000) fires dataset drift with
  accuracy 0.124. Similar ≤1–2 batch detection at 19,500 (delay 500 rows to
  the next batch start) and 33,240 (760 rows). The close pair at
  38,682/39,510 is not separately resolvable at 1,000-row batching in the
  segment immediately after — drift continues firing from row 47,000.
- **An early false-ish alarm:** dataset drift + RETRAIN fire at row 12,000,
  *before* the first changepoint, while accuracy is still 0.787. The
  reference is only the first 8,000 rows, so within-segment drift accumulates
  against it — a concrete example of reference-window staleness producing
  alerts ahead of any measured degradation (the engine still escalated
  because older labeled batches showed significant change vs that same stale
  reference). Worth knowing before trusting early RETRAINs.
- **Train-window accuracy flatters the champion:** 0.9999 on train vs 0.786
  on the first streamed labeled batch, before any changepoint — the frozen
  model does not generalize perfectly even within the first segment.

## Majority baseline & retrain-on-window recovery (both datasets)

Standalone analysis (`docs/case-study/recovery_analysis.py`, outputs in
`recovery_results.json` + `recovery/*.csv`): always-predict-majority baseline,
and a recovery model retrained every batch on the most recent 8–10k rows whose
labels would have arrived under the 2-batch delay.

| Dataset | Majority (mean acc) | Frozen (mean acc) | Retrain-on-window (mean acc) |
| --- | --- | --- | --- |
| Elec2 | 0.576 | 0.733 | 0.722 (last batch 0.843 vs frozen 0.807) |
| INSECTS | 0.161 (≈ chance 0.167) | 0.551 | 0.484 (last batch 0.232) |
| Synthetic concept-flip (post-shift batches only) | 0.497 | 0.127 | 0.632 (last batch 0.854 vs frozen 0.148) |

Findings:

- **INSECTS below-chance accuracy is real, not an encoding bug.** The frozen
  model's mean accuracy in the segment after the first changepoint is 0.101 —
  below both chance (0.167) and the majority baseline (~0.16). The same
  label/prediction pipeline scores 0.73–0.79 before that changepoint, so a
  label permutation bug would have collapsed accuracy everywhere, not just
  after a temperature jump. Mechanism: the temperature shift moves each
  species' wingbeat features into other classes' regions, so the frozen
  classifier is *systematically* wrong — worse than guessing.
- **Synthetic controls (hand-built, not real data).** Offline recovery
  numbers (`docs/case-study/synthetic_recovery.py`, outputs
  `synthetic_recovery_results.json` + `synthetic_recovery.csv`): stationary
  Gaussian features, abrupt sign-flipped concept at row 20,000
  (`P(y=1)=sigmoid(±3(x1+x2))`). Post-shift, the frozen champion collapses to
  **0.127** mean accuracy while the same delay-batched retrain-on-window
  recovery reaches **0.632** (last batch 0.854 vs 0.148; recovery beats frozen
  in 18 of 20 post-shift batches once labels arrive). Pre-shift, where nothing
  changed, recovery earns nothing (0.868 vs frozen 0.871) — retraining is not
  free upside, it is the remedy *when the concept actually moved*.
  **What the real recommendation engine does with this scenario is different:**
  features are stationary by construction, so dataset drift never fires, and
  the degradation lands on **R5 (INVESTIGATE)** — verified end to end in
  `tests/integration/test_synthetic_controls.py`. R4a (validated RETRAIN) is
  demonstrated only by the second hand-built control in the same file:
  covariate drift **and** a concept flip, where a real-framework challenger
  (LightGBM) beats the frozen predictions — that combination reaches
  `R4a_drift_degraded_challenger_validated`. Elec2/INSECTS remain R4b-shaped
  (degradation measured, no challenger has beaten frozen).
- **Retraining on a recent window does not recover either real stream.**
  Elec2: recovery ≈ frozen on average (0.722 vs 0.733), better only on the
  last batch. INSECTS: recovery is *worse* than frozen (0.484 vs 0.551) —
  a sliding window spanning a changepoint (plus 2-batch label delay) trains
  on a mixture of concepts and compromises between them. "Just retrain" is
  not a generic fix; *when* and *on what window* matters, which is why this
  tool recommends RETRAIN with evidence rather than auto-retraining.

## Honest limitations of this study

- One model per dataset; Elec2 seeds were inert (deterministic learner), delay
  varied (0/2/5). No claim generalizes beyond these streams.
- Features are River's distributed (scaled) version of the electricity data.
- The reference window is the same first 10,000 rows the model trained on, so
  the baseline comparison is optimistic about the champion.
- This run found (and we fixed) real bugs: binary labels submitted as CSV
  strings crashed the metrics layer (`pos_label=1` vs `'1'`, see
  `tests/unit/test_performance.py::test_binary_metrics_accept_string_labels`),
  plus the two masking bugs in finding 2 (issue #10), plus object-dtype
  integer labels rejected by sklearn in multiclass comparison (INSECTS run).
