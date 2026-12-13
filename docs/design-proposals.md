# Design proposals (owner decisions recorded 2026-12-13 — implemented)

This document proposed options for two design questions. The owner decided on
2026-12-13: **streaming Option A** (push rows into an active ingestion stream)
and **RETRAIN Option C** (two-tier R4a/R4b). Both are implemented; the option
analysis below is kept as the decision record.

## 1. Real-row streaming ingestion (#54)

Today streaming is a labeled simulator: `POST /stream/start` generates
scenarios with a hardcoded `temperature`/`consumption` schema
(`_build_processor` in `app/api/stream.py`). Real production rows cannot be
streamed in. The batch pipeline already ingests real rows (with full
schema-driven drift analysis), so the gap is specifically *streaming*
detectors (per-feature ADWIN, error-stream DDM) over live rows.

### Option A — Push rows into an active stream (recommended first step)

- `start_stream` gains a `source: "simulator" | "ingestion"` mode. In
  ingestion mode no scenario is generated; the manager waits for rows.
- New `POST /projects/{id}/stream/rows` accepts `{rows: [...]}` (JSON objects
  or columnar), validated against the project schema (numeric/categorical
  feature columns + optional `prediction`/`target` for the error monitor).
  Rows are fed through the existing `StreamProcessor` in arrival order;
  events persist and fan out over the existing SSE channel unchanged.
- Processor state stays in the in-memory manager (same single-worker
  constraint as today, already guarded). No new persistence.

Pros: smallest change that makes ADWIN/DDM useful on real data; reuses all
existing event/SSE/UI machinery. Cons: ingestion only works while a stream
session is open (by design — a "stream session" is the unit of work);
rows posted with no active stream get a clear 409.

### Option B — Stateless per-batch streaming detectors

- On each batch upload, additionally run per-feature ADWIN across batch
  boundaries by persisting minimal detector state (window mean/var/count)
  per project+feature in the DB.
- Pros: works with the existing batch flow, no session concept. Cons: ADWIN
  state serialization is fiddly (river detectors aren't picklable-by-design
  for our purposes), semantics get murky (is a "row" a stream event if it
  arrives in a 10k batch?), duplicates the batch drift signal.

### Option C — External stream processor (Kafka/Kinesis/etc.)

Out of scope for this project's size; noted only for completeness.

**Recommendation: Option A**, with rows validated against the model
`feature_schema` (unknown columns → 422 listing them; categorical values
passed through as-is for the error monitor only). Follow-up could add
Option B's cross-batch persistence if users ask for always-on detection.

## 2. Should RETRAIN require a challenger victory? (#10 follow-up)

Current rule R4: dataset drift **and** bootstrap-measured degradation →
`RETRAIN`. Question: should that be downgraded to `INVESTIGATE` unless a
retrain-on-window challenger *also* beats the frozen champion?

Evidence from the case studies (`docs/case-study.md`, `recovery_results.json`):

- Elec2: R4 fired RETRAIN in 28/34 post-label evaluations. The
  retrain-on-window recovery model scored **0.722 vs frozen 0.733** mean
  accuracy — it did *not* beat the frozen model, despite real measured
  degradation (accuracy 0.905 → 0.549 min).
- INSECTS: recovery 0.484 vs frozen 0.551 — again worse. Degradation there
  was severe (post-changepoint segment 0.101) yet window retraining hurt.

### Option A — Keep R4 as-is

RETRAIN is a *recommendation*, never an execution: nothing retrains
automatically, promotion is explicit, and R4 already requires measured
degradation (not drift alone). Gating on a challenger would have suppressed
every RETRAIN in both studies despite proven degradation — the challenger
comparison answers a different question ("is this specific new model
better?") than R4 does ("has the champion measurably degraded?").

### Option B — Downgrade R4 to INVESTIGATE unless challenger beats frozen

Safer against false retrains; aligns action with demonstrated remedy.
Costs: suppresses the strongest signal precisely when the champion is
proven bad but the window/hyperparameters are wrong (both case studies);
couples the recommendation to challenger availability (extras, labeled
window size ≥100, margin rule).

### Option C — Two-tier RETRAIN (recommended)

Keep R4 → RETRAIN, but distinguish in severity/copy:
`RETRAIN` when degradation is measured, with evidence noting whether a
challenger has been evaluated/beaten (`R4a` validated vs `R4b` unvalidated),
and webhook/UI copy recommending a challenger run first. Promotion flow
already exists for the validated path. No signal is lost; the action's
meaning gets sharper.

**Recommendation: Option C.** It preserves the degradation signal that both
case studies proved valuable, makes the "validate before you retrain"
expectation explicit in the recommendation itself, and avoids making the
top-tier action depend on challenger infrastructure that empirically
underperforms frozen models on non-stationary windows.

## Decisions (recorded 2026-12-13)

1. Streaming: **Option A** — `POST /stream/start` with `{"source": "ingestion"}`
   plus `POST /stream/rows` (#54). Implemented as proposed, with two recorded
   tightenings: ingestion requires a valid API key (anonymous demo simulation
   never covers real-row writes), and each push is capped at 10,000 rows.
2. RETRAIN policy: **Option C** — two-tier R4a/R4b in
   `app/services/recommend/rules.py`. Implemented as proposed: R4a when a
   challenger beats the champion, R4b (with "validate before promotion" copy)
   otherwise; action/severity for the unvalidated path are unchanged.
