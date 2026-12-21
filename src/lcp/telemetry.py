"""OpenTelemetry traces and Prometheus metrics.

Traces: the gateway continues the caller's W3C trace (`traceparent`), adds spans for guardrails, routing,
cache, budget and each provider attempt, and passes `traceparent` on to the provider, so app -> gateway ->
provider is one trace (the bundled simulator joins it too). Without `OTEL_EXPORTER_OTLP_ENDPOINT` nothing is
exported. Metrics: `/metrics` on the gateway, in the Prometheus text format.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_configured = False


def init_tracing(service: str) -> TracerProvider | None:
    """Install a tracer provider named `service`; idempotent (None when already installed)."""
    global _configured
    if _configured:
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True
    return provider


def tracer(name: str) -> trace.Tracer:
    """A tracer for our own spans."""
    return trace.get_tracer(name)


def current_trace_id() -> str | None:
    """Hex trace id of the active span."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


class Metrics:
    """The gateway's Prometheus metrics (one registry per app, so tests stay independent)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        labels = ("tenant", "route", "model", "status", "cache")
        self.requests = Counter("lcp_requests", "Requests by outcome", labels, registry=self.registry)
        self.latency = Histogram(
            "lcp_request_latency_seconds",
            "End-to-end latency seen by the caller",
            ("tenant", "route", "cache"),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
            registry=self.registry,
        )
        self.overhead = Histogram(
            "lcp_gateway_overhead_seconds",
            "Time spent in the gateway outside provider calls",
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.tokens = Counter("lcp_tokens", "Tokens", ("tenant", "model", "direction"), registry=self.registry)
        self.cost = Counter("lcp_cost_usd", "Cost in USD", ("tenant", "model"), registry=self.registry)
        self.guardrails = Counter(
            "lcp_guardrail_actions", "Guardrail findings", ("tenant", "rule", "action"), registry=self.registry
        )
        self.cache = Counter("lcp_cache_lookups", "Cache lookups", ("tenant", "result"), registry=self.registry)
        self.provider_errors = Counter(
            "lcp_provider_errors", "Failed provider attempts", ("provider", "status"), registry=self.registry
        )
        self.breaker = Gauge(
            "lcp_breaker_open", "1 while a provider's circuit breaker is open", ("provider",), registry=self.registry
        )
        self.fallbacks = Counter(
            "lcp_fallbacks", "Requests served by a fallback model", ("route",), registry=self.registry
        )
        self.budget_blocks = Counter(
            "lcp_budget_blocks", "Requests refused by a hard budget limit", ("tenant",), registry=self.registry
        )
        self.writer_dropped = Gauge(
            "lcp_writer_dropped", "Log items dropped because the queue was full", registry=self.registry
        )
