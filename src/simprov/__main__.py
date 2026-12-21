"""Run the simulated providers: `simprov serve --port 9000`."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from simprov.app import create_app
from simprov.config import load_config
from simprov.engine import Engine


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="simprov", description="Simulated LLM providers (fictional models).")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="serve the four provider APIs")
    serve.add_argument("--host", default="0.0.0.0")  # noqa: S104 - runs in a container
    serve.add_argument("--port", type=int, default=9000)
    serve.add_argument("--config", type=Path, default=Path(os.environ.get("SIM_CONFIG", "config/sim.yaml")))
    args = parser.parse_args(argv)

    engine = Engine(
        load_config(args.config),
        time_scale=float(os.environ.get("SIM_TIME_SCALE", "1.0")),
        timeout_hang_s=float(os.environ.get("SIM_TIMEOUT_HANG_S", "120")),
    )
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "simulated-providers"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
    app = create_app(engine, os.environ.get("SIM_API_KEY", ""), os.environ.get("SIM_ADMIN_TOKEN", ""))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
