# Deployment

## Install shapes (ADR-012)

| Install | Provides |
| --- | --- |
| `pip install modeldriftwatch` | Core: drift, performance, recommendations, charts/reports without the Evidently appendix |
| `.[streaming]` | + River ADWIN/DDM stream monitors |
| `.[reports]` | + Evidently cross-check/appendix in reports |
| `.[challengers]` | + River online challenger and LightGBM challenger |
| `.[all]` | All optional extras (what the Dockerfile installs) |

Using a feature whose library is missing returns HTTP 503 with the exact
install command (e.g. `pip install "modeldriftwatch[streaming]"`), and the
report builder degrades to `"available": false` for the Evidently appendix.

## Measured footprint (2026-12-11, honest limits)

- **Docker image size: 1.23 GB slim** (`[server,streaming,challengers]`, no Evidently stack) — measured 2026-12-12 by the CI `docker-build` job on run 49021755381 (`docker images modeldriftwatch:ci`), confirmed 1.23 GB on run 49076391759. The full `.[all]` image measured 1.53 GB (run 48779538521). Re-measure locally with `docker build -t modeldriftwatch . && docker images modeldriftwatch`.
- **Layer breakdown (`docker history`, run 49076391759)**: the `/opt/venv` copy is the dominant layer at **846 MB** (~69% of the image); the `python:3.12-slim` base contributes ~134 MB (87.7 MB Debian base + 41.4 MB Python install + 4.9 MB apt layer); everything else (app code, `benchmarks/results` 520 kB, `scripts` 24.6 kB, user/data setup) is under 1 MB combined. Any meaningful size cut must therefore come from the slim extras/`requirements-slim.lock` contents (the venv), not from the base image or app copies — e.g. dropping `challengers` (LightGBM/River) from the slim lock would be the lever, at the cost of the challenger endpoints degrading to 503 (see Install shapes above).
- **Idle RAM (local proxy, not Docker): ~215 MB working set** for the uvicorn
  process tree (base install, SQLite, `/health` only, Python 3.13.7, Windows).
  Measured by launching uvicorn from a base-only venv, waiting for `/health`,
  and summing `WorkingSet64` over the process tree.
- **Peak RAM under seeded load (Docker, measured): 206–287 MB** — CI
  `docker-build` job (runs 48950320770 / 48950634286 / 49007148115 /
  49021755381) boots the
  image, runs migrations + `seed_demo.py --force` + uvicorn in-container, and
  polls `docker stats` every 0.5s throughout: ~159–173 MB after seeding,
  **254 MB, 275 MB, 287 MB peaks** on the full image and **206 MB peak** on
  the slim image (run 49021755381). The seed path
  exercises reference upload, drifted batch + labels, recommendation, and
  report generation.

**Does it fit a 512 MB free tier?** For the seeded-demo workload, **yes,
measured**: peaks of 206–287 MB in Docker leave roughly half the tier free
(the 1.23 GB slim image size is disk, not RAM). Honest caveat: much larger batches or
heavier reports than the demo can exceed this — peak scales with frame size.
The optional libraries are imported lazily, so idle RSS does not include
river/evidently/lightgbm.

## Ingestion stream memory ceiling

Live ingestion streams are in-memory per process (single-worker constraint).
Bounded by settings: the unprocessed-row queue holds at most
`DRIFTWATCH_STREAM_ROW_QUEUE_MAXSIZE` rows (default 10,000; pushes beyond
that return 429 with `Retry-After`), and retained rows/events for
`/stream/series` form a ring buffer of `DRIFTWATCH_STREAM_MAX_RETAINED_ROWS`
(default 50,000; older rows fall out of the chart window, but detected
events are persisted to the DB). Detector work runs off the event loop in
batches of 100. **Unprocessed rows are lost on restart** — only persisted
events survive. Sizing rule of thumb: ceiling ≈ (queue + retained) rows ×
per-row dict/frame footprint for your schema width; raise the caps only if
your container RAM budget accounts for it.

## Health endpoints

- `/health` is **liveness only** — it returns `{"status":"ok"}` without touching the database (safe for load-balancer liveness probes, useless for detecting a dead DB).
- `/ready` runs `SELECT 1` and returns 503 `not_ready` when the database is unreachable — use it for readiness probes and uptime monitors (the keep-alive workflow pings `/ready`).

## Durable demo: escaping the 30-day Postgres expiry

The Render Blueprint's free Postgres expires 30 days after creation. Two
durable alternatives (pick one; neither needs code changes):

### Option A — SQLite fallback mode (single-node demos)

SQLite is a supported runtime (the engine sets `check_same_thread=False` for
it; migrations and the whole API run on it — proved by the test suite and by
`tests/integration/test_sqlite_demo.py`, which restarts the app on the same
file and finds the data intact).

```bash
export DRIFTWATCH_DATABASE_URL=sqlite:///./data/demo.db   # PowerShell: $env:DRIFTWATCH_DATABASE_URL="sqlite:///./data/demo.db"
python -m alembic upgrade head
python scripts/seed_demo.py
uvicorn modeldriftwatch.app.main:app --host 0.0.0.0 --port 8000
```

Caveats, honestly: SQLite is single-writer — fine for a portfolio demo, not
for concurrent production traffic. On hosts with an ephemeral filesystem
(Render free tier) the file still vanishes on restart/redeploy, but with
`DRIFTWATCH_SEED_DEMO=true` the boot CMD re-seeds the demo, so the public
demo always comes back.

### Option B — external free Postgres

Create a free Postgres database on an external provider (e.g. Neon's or
Supabase's free tier — create it in their UI; this repo cannot provision it
for you), then set the service's `DRIFTWATCH_DATABASE_URL` to its connection
string (the app normalizes `postgres://`/`postgresql://` to the psycopg v3
driver). Remove the Blueprint database block so Render does not also
provision the expiring one. The Docker CMD already runs migrations on boot.

## Runtime

- Docker: `docker compose up --build` (Postgres + app, migrates, seeds demo, serves :8000).
- Render: `render.yaml` Blueprint (free web; SQLite in-container by default — see
  "Durable demo" above for Postgres options).
- Local: venv + `modeldriftwatch serve` (or `uvicorn modeldriftwatch.app.main:app`)
  with `DRIFTWATCH_DATABASE_URL` set (SQLite works for local/demo use).
- Public-demo simulation: set `DRIFTWATCH_DEMO_SIMULATION=true` to allow
  unauthenticated, rate-limited stream/simulate calls on the seeded demo
  project only (see `SECURITY.md`); `DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT=1`
  on Render so per-IP limits key on the real client appended by Render's one
  trusted proxy hop (forged leftmost XFF entries are ignored; local `serve`
  defaults to `0` = header ignored).
