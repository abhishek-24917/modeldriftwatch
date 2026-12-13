# syntax=docker/dockerfile:1
# Slim two-stage build: exact deployment versions come from
# requirements-slim.lock ([server,streaming,challengers] — no Evidently
# reports stack and no plotly; reports degrade gracefully without either);
# the app itself is installed from the local source tree in the builder.
# After installing, package test suites and pip itself are pruned from the
# venv (runtime never runs them; measured in CI docker job).
# Python 3.12 is the canonical runtime (widest ML wheel coverage).
FROM python:3.12-slim AS builder
WORKDIR /build
COPY pyproject.toml README.md requirements-slim.lock ./
COPY modeldriftwatch ./modeldriftwatch
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements-slim.lock \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps . \
    && find /opt/venv/lib/python3.12/site-packages -type d -name tests -prune -exec rm -rf {} + \
    && /opt/venv/bin/pip uninstall -y pip

FROM python:3.12-slim AS runtime
RUN groupadd --system appuser && useradd --system --gid appuser appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# Runtime-only extras (migrations ship inside the installed package):
COPY scripts ./scripts
COPY benchmarks/results ./benchmarks/results
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN mkdir -p data/storage && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'))"
# Migrate (packaged migrations via the console script), optionally restore
# the seeded demo (free-tier filesystems are ephemeral), then serve.
# DRIFTWATCH_SEED_DEMO=true enables the boot-time restore. PORT env is
# honored by `modeldriftwatch serve` (default 8000).
CMD ["sh", "-c", "ok=0; for i in $(seq 1 30); do modeldriftwatch db upgrade && ok=1 && break; echo 'database not ready; retrying migrations in 5s...'; sleep 5; done; [ $ok = 1 ] || exit 1; if [ \"$DRIFTWATCH_SEED_DEMO\" = \"true\" ]; then python scripts/seed_demo.py --if-needed || true; fi; modeldriftwatch serve --host 0.0.0.0"]
