"""Run the local OIDC provider: `oidcmock serve`."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from oidcmock.app import build, create_app


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="oidcmock", description="Local OpenID Connect provider for development.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="0.0.0.0")  # noqa: S104 - runs in a container
    serve.add_argument("--port", type=int, default=8762)
    args = parser.parse_args(argv)
    idp = build(
        issuer=os.environ.get("OIDC_ISSUER", "http://127.0.0.1:8762"),
        users_path=Path(os.environ.get("OIDC_USERS", "config/admin-users.yaml")),
        keys_dir=Path(os.environ.get("OIDC_KEYS_DIR", "/idp")),
        redirect_uris=tuple(os.environ.get("OIDC_REDIRECT_URIS", "http://127.0.0.1:8761/auth/callback").split(",")),
    )
    uvicorn.run(create_app(idp), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
