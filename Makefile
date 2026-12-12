# ModelDriftWatch — development tasks (Unix shells / GNU make).
# Windows PowerShell equivalents (from repo root, venv activated):
#   test:       .\.venv\Scripts\python -m pytest --cov=modeldriftwatch.app --cov-report=term-missing
#   lint:       .\.venv\Scripts\python -m ruff check . ; .\.venv\Scripts\python -m ruff format --check modeldriftwatch tests examples
#   typecheck:  .\.venv\Scripts\python -m mypy
#   migrate:    modeldriftwatch db upgrade
#   seed:       .\.venv\Scripts\python scripts/seed_demo.py
#   benchmark:  .\.venv\Scripts\python -m benchmarks.run_benchmarks
.PHONY: up down test lint typecheck seed benchmark migrate

up:        ## docker compose up (app + Postgres)
	docker compose up --build

down:
	docker compose down -v

test:        ## pytest with coverage (services target >=85%)
	python -m pytest --cov=modeldriftwatch.app --cov-report=term-missing

lint:
	python -m ruff check .
	python -m ruff format --check modeldriftwatch tests examples

typecheck:
	python -m mypy

migrate:     ## alembic upgrade head
	modeldriftwatch db upgrade

seed:        ## seeded public demo (electricity project with drift scenario)
	python scripts/seed_demo.py

benchmark:   ## detector benchmark harness (results in benchmarks/results/)
	python -m benchmarks.run_benchmarks
