"""ModelDriftWatch CLI (argparse — stdlib, no new dependency).

Examples::

    modeldriftwatch create-project churn --task-type binary
    modeldriftwatch upload-reference --project 1 --file reference.csv
    modeldriftwatch log-batch --project 1 --file batch.csv
    modeldriftwatch submit-labels --project 1 --batch-id 7 --file labels.csv
    modeldriftwatch recommendation --project 1

Auth: pass ``--api-key`` or set ``MODELDRIFTWATCH_API_KEY``; it is sent as
the ``X-API-Key`` header required by write endpoints when the server has
``DRIFTWATCH_API_KEY`` configured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

import httpx

from modeldriftwatch.client import ModelDriftWatchClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modeldriftwatch", description=__doc__)
    parser.add_argument(
        "--base-url", default=os.environ.get("MODELDRIFTWATCH_URL", "http://localhost:8000")
    )
    parser.add_argument("--api-key", default=os.environ.get("MODELDRIFTWATCH_API_KEY", ""))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("create-project", help="Create a project")
    p.add_argument("name")
    p.add_argument(
        "--task-type", default="regression", choices=["regression", "binary", "multiclass"]
    )
    p.add_argument("--description", default=None)

    p = sub.add_parser("get-project", help="Fetch a project by id")
    p.add_argument("--project", type=int, required=True)

    for name, help_text in (
        ("upload-reference", "Upload the reference dataset (CSV)"),
        ("log-batch", "Upload a current batch (CSV) and run drift analysis"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--project", type=int, required=True)
        p.add_argument("--file", required=True)

    p = sub.add_parser("submit-labels", help="Submit delayed labels (CSV: row_key,label)")
    p.add_argument("--project", type=int, required=True)
    p.add_argument("--batch-id", type=int, required=True)
    p.add_argument("--file", required=True)

    p = sub.add_parser("recommendation", help="Print the latest recommendation")
    p.add_argument("--project", type=int, required=True)

    p = sub.add_parser("alerts", help="List alert events for a project")
    p.add_argument("--project", type=int, required=True)

    p_db = sub.add_parser("db", help="Database administration (server extra)")
    p_db_sub = p_db.add_subparsers(dest="db_command", required=True)
    p_db_sub.add_parser("upgrade", help="Run Alembic migrations to head")

    p = sub.add_parser("serve", help="Run the API server (server extra)")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    return parser


def _db_upgrade() -> int:
    try:
        from alembic.config import Config

        import modeldriftwatch
        from alembic import command
    except ImportError:
        print(
            "error: server dependencies are not installed; "
            'install with: pip install "modeldriftwatch[server]"',
            file=sys.stderr,
        )
        return 1
    from pathlib import Path

    script_location = Path(modeldriftwatch.__file__).resolve().parent / "alembic"
    cfg = Config()
    cfg.set_main_option("script_location", str(script_location))
    cfg.set_main_option("path_separator", "os")
    command.upgrade(cfg, "head")
    print("database upgraded to head")
    return 0


def _serve(host: str, port: int) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "error: server dependencies are not installed; "
            'install with: pip install "modeldriftwatch[server]"',
            file=sys.stderr,
        )
        return 1
    # Never let uvicorn rewrite the client from X-Forwarded-For: its
    # leftmost-entry handling is spoofable. The app derives the rate-limit
    # client IP itself (DRIFTWATCH_CLIENT_IP_HEADER first, then the rightmost
    # trusted XFF segment via DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT).
    # Local default trusts neither; Render sets the count to 0 and uses
    # CF-Connecting-IP (its XFF chain ends in an internal hop).
    uvicorn.run("modeldriftwatch.app.main:app", host=host, port=port, proxy_headers=False)
    return 0


def main(argv: Sequence[str] | None = None, http_client: httpx.Client | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "db":
        return _db_upgrade()
    if args.command == "serve":
        return _serve(args.host, args.port)
    client = ModelDriftWatchClient(
        args.base_url, api_key=args.api_key or None, http_client=http_client
    )
    try:
        result: Any
        if args.command == "create-project":
            result = client.create_project(args.name, args.task_type, args.description)
        elif args.command == "get-project":
            result = client.get_project(args.project)
        elif args.command == "upload-reference":
            result = client.log_batch(args.project, args.file, reference=True)
        elif args.command == "log-batch":
            result = client.log_batch(args.project, args.file)
        elif args.command == "submit-labels":
            result = client.submit_labels(args.project, args.batch_id, args.file)
        elif args.command == "recommendation":
            result = client.get_recommendation(args.project)
        elif args.command == "alerts":
            result = client.list_alerts(args.project)
        else:  # pragma: no cover - argparse enforces choices
            result = {"error": f"unknown command {args.command}"}
    except Exception as exc:  # noqa: BLE001 - CLI surface: print, exit nonzero
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
