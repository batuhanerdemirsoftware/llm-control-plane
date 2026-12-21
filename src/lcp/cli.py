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


def _serve_admin(args: argparse.Namespace) -> int:
    from lcp.admin.app import create_app

    uvicorn.run(create_app(Settings()), host=args.host, port=args.port, log_level="warning", proxy_headers=False)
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


def _bench(args: argparse.Namespace) -> int:
    from lcp.bench import run_bench

    settings = Settings()
    catalog = load_catalog(settings.catalog_path, settings.pricing_path)
    run = run_bench(
        args.gateway, settings.database_url, resolve_pepper(settings.key_pepper, settings.keys_dir), catalog,
        args.data, args.out, args.models or None, args.limit, args.concurrency, args.judge, publish=not args.dry_run,
    )  # fmt: skip
    print((args.out / f"{run['run_id']}.md").read_text())
    return 0


def _audit(args: argparse.Namespace) -> int:
    from lcp.audit import run_audit

    settings = Settings()
    catalog = load_catalog(settings.catalog_path, settings.pricing_path)
    report = run_audit(
        args.gateway, settings.database_url, resolve_pepper(settings.key_pepper, settings.keys_dir), catalog,
        args.policy, args.baseline, args.out, args.limit, args.concurrency, args.monthly_requests,
    )  # fmt: skip
    target = args.out / report["run_id"]
    from lcp.report import render_files

    render_files(report, target, pdf=not args.no_pdf)
    b, a = report["before"], report["after"]
    print(f"{report['run_id']}: {report['workload']['n']} requests")
    print(f"  cost per 1k   {b['cost_per_1k_usd']} -> {a['cost_per_1k_usd']} USD")
    print(
        f"  latency p50   {b['latency']['p50']} -> {a['latency']['p50']} ms, "
        f"p95 {b['latency']['p95']} -> {a['latency']['p95']} ms"
    )
    print(f"  cache hits    {a['cache_hit_rate']:.1%}")
    print(f"  report        {target}")
    return 0


def _report(args: argparse.Namespace) -> int:
    import json

    from lcp.report import render_files

    for path in render_files(json.loads((args.run / "report.json").read_text()), args.run, pdf=not args.no_pdf):
        print(path)
    return 0


def _demo_traffic(args: argparse.Namespace) -> int:
    import asyncio

    from lcp.demo import run

    statuses = asyncio.run(
        run(args.gateway, Settings().keys_dir / "demo-keys.json", args.minutes, args.rate, args.seed)
    )
    print(", ".join(f"HTTP {code}: {n}" for code, n in sorted(statuses.items())))
    return 0


def _synth(args: argparse.Namespace) -> int:
    from lcp.synth import generate_all

    for name, count in generate_all(args.out, full_workload=args.full).items():
        print(f"{name}: {count}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="lcp", description="LLM control plane")
    sub = parser.add_subparsers(dest="command", required=True)
    gw = sub.add_parser("serve-gateway", help="the OpenAI-compatible data plane")
    gw.add_argument("--host", default="0.0.0.0")  # noqa: S104 - runs in a container
    gw.add_argument("--port", type=int, default=8000)
    gw.set_defaults(func=_serve_gateway)
    ad = sub.add_parser("serve-admin", help="the admin UI (control plane)")
    ad.add_argument("--host", default="0.0.0.0")  # noqa: S104 - runs in a container
    ad.add_argument("--port", type=int, default=8761)
    ad.set_defaults(func=_serve_admin)
    sd = sub.add_parser("seed", help="load the demo tenants into an empty database")
    sd.add_argument("--tenants", type=Path, default=Path("config/tenants.yaml"))
    sd.set_defaults(func=_seed)
    vf = sub.add_parser("verify-log", help="recompute the audit log's hash chain")
    vf.set_defaults(func=_verify)
    gateway_url = os.environ.get("GATEWAY_URL", "http://gateway:8000")
    bn = sub.add_parser("bench", help="score every chat model on the benchmark sets; publish the leaderboard")
    bn.add_argument("--gateway", default=gateway_url)
    bn.add_argument("--data", type=Path, default=Path("data/bench"))
    bn.add_argument("--out", type=Path, default=Path("/reports"))
    bn.add_argument("--models", nargs="*")
    bn.add_argument("--limit", type=int, help="items per task (default: all)")
    bn.add_argument("--concurrency", type=int, default=32)
    bn.add_argument("--judge", help="also ask this model to judge answers (secondary signal)")
    bn.add_argument(
        "--dry-run", action="store_true", help="score and write the report, but keep the stored leaderboard"
    )
    bn.set_defaults(func=_bench)
    au = sub.add_parser("audit", help="replay the workload before/after and write the cost & safety report")
    au.add_argument("--gateway", default=gateway_url)
    au.add_argument("--policy", type=Path, default=Path("config/policies/ledgerleaf.yaml"))
    au.add_argument("--baseline", type=Path, default=Path("config/policies/audit-baseline.yaml"))
    au.add_argument("--out", type=Path, default=Path("/reports"))
    au.add_argument("--limit", type=int, help="replay only the first N requests")
    au.add_argument("--concurrency", type=int, default=16)
    au.add_argument("--monthly-requests", type=int, default=250_000, help="assumed volume for budget recommendations")
    au.add_argument("--no-pdf", action="store_true")
    au.set_defaults(func=_audit)
    rp = sub.add_parser("report", help="render an audit run's report.json as HTML and PDF again")
    rp.add_argument("run", type=Path, help="the run directory, e.g. /reports/audit-...")
    rp.add_argument("--no-pdf", action="store_true")
    rp.set_defaults(func=_report)
    dt = sub.add_parser("demo-traffic", help="send the synthetic workload through the demo keys (fills the dashboards)")
    dt.add_argument("--gateway", default=gateway_url)
    dt.add_argument("--minutes", type=float, default=5)
    dt.add_argument("--rate", type=float, default=4, help="requests per second")
    dt.add_argument("--seed", type=int, default=20270105)
    dt.set_defaults(func=_demo_traffic)
    sy = sub.add_parser("synth", help="regenerate the synthetic benchmark sets and workload sample")
    sy.add_argument("--out", type=Path, default=Path("data"))
    sy.add_argument("--full", action="store_true", help="also write the full 1,000-request workload")
    sy.set_defaults(func=_synth)
    args = parser.parse_args(argv)
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"), os.environ.get("LOG_FORMAT", "json"))
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
