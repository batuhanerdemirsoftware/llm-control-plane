"""`lcp` command line: serve the gateway or the admin UI, seed, verify the audit chain, run benchmarks and audits."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from lcp.catalog import load_catalog
from lcp.keys import resolve_pepper
from lcp.logging import configure_logging
from lcp.settings import Settings


def _serve_gateway(args: argparse.Namespace) -> int:
    from lcp.gateway import create_app

    uvicorn.run(create_app(Settings()), host=args.host, port=args.port, log_level="warning", access_log=False,
                proxy_headers=False, timeout_keep_alive=30)  # fmt: skip
    return 0


def _seed(args: argparse.Namespace) -> int:
    from lcp.seed import seed

    settings = Settings()
    catalog = load_catalog(settings.catalog_path, settings.pricing_path)
    done = seed(
        settings.database_url,
        args.tenants,
        catalog,
        resolve_pepper(settings.key_pepper, settings.keys_dir),
        settings.keys_dir,
    )
    print("seeded demo tenants" if done else "tenants already exist; nothing seeded")
    return 0


def _verify(args: argparse.Namespace) -> int:
    from lcp.audit_log import verify_chain

    result = verify_chain(Settings().database_url)
    print(result.message)
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="lcp", description="LLM control plane")
    sub = parser.add_subparsers(dest="command", required=True)
    gw = sub.add_parser("serve-gateway", help="the OpenAI-compatible data plane")
    gw.add_argument("--host", default="0.0.0.0")  # noqa: S104 - runs in a container
    gw.add_argument("--port", type=int, default=8000)
    gw.set_defaults(func=_serve_gateway)
    sd = sub.add_parser("seed", help="load the demo tenants into an empty database")
    sd.add_argument("--tenants", type=Path, default=Path("config/tenants.yaml"))
    sd.set_defaults(func=_seed)
    vf = sub.add_parser("verify-log", help="recompute the audit log's hash chain")
    vf.set_defaults(func=_verify)
    args = parser.parse_args(argv)
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"), os.environ.get("LOG_FORMAT", "json"))
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
