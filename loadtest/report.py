"""Turn the k6 summary and the gateway's counters into the Markdown table for the README."""

import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
before, after = json.loads(sys.argv[2]), json.loads(sys.argv[3])
rate, phase_s = sys.argv[4], sys.argv[5]
metrics = summary["metrics"]


def row(name: str) -> tuple[float, float, float, int, float]:
    lat = metrics[f"lcp_latency{{phase:{name}}}"]["values"]
    fail = metrics[f"lcp_failed{{phase:{name}}}"]["values"]
    return lat["p(50)"], lat["p(95)"], lat["p(99)"], int(lat["count"]), fail["rate"]


labels = {
    "direct_echo": "Direct to the simulator (bench-echo, ~1 ms model)",
    "gateway_echo": "Through the gateway, same model, no cache",
    "gateway_echo_cached": "Through the gateway, exact-cache hits",
    "gateway_mini": "Through the gateway, orion-mini, no cache",
    "gateway_mini_cached": "Through the gateway, orion-mini, exact-cache hits",
    "failover_before": "Failover route, before the outage",
    "failover_outage": "Failover route, sim-openai failing every call",
    "failover_after": "Failover route, after the outage",
}
print(
    f"k6 at {rate} requests/s per phase, {phase_s} s phases (failover: {2 * int(phase_s)} s, outage in the middle).\n"
)
print("| Phase | Requests | p50 ms | p95 ms | p99 ms | Failed |")
print("|---|---|---|---|---|---|")
values = {}
values_n = {}
for name, label in labels.items():
    p50, p95, p99, n, fail = row(name)
    values[name] = (p50, p95)
    values_n[name] = n
    print(f"| {label} | {n} | {p50:.1f} | {p95:.1f} | {p99:.1f} | {fail:.2%} |")
overhead50 = values["gateway_echo"][0] - values["direct_echo"][0]
overhead95 = values["gateway_echo"][1] - values["direct_echo"][1]
fallbacks = after["fallbacks"] - before["fallbacks"]
errors = {k: v - before["provider_errors"].get(k, 0) for k, v in after["provider_errors"].items()}
print(f"\nGateway overhead (gateway minus direct, same model): p50 {overhead50:.1f} ms, p95 {overhead95:.1f} ms.")
sim = json.loads(sys.argv[6])
injected = sum(v for k, v in sim["failures"].items() if k.endswith(":injected"))
short = sum(v for k, v in errors.items() if k.endswith("breaker_open"))
print(
    f"During the outage {values_n['failover_outage']} requests were sent; {injected} calls reached the failing provider "
    f"(the rest were stopped by its open circuit breaker: {short:.0f} skipped attempts) and "
    f"{fallbacks:.0f} requests were answered by the fallback model."
)
print(
    "Failed provider attempts, all phases: "
    + (", ".join(f"{k}: {v:.0f}" for k, v in sorted(errors.items()) if v and not k.endswith("breaker_open")) or "none")
    + " (the simulator's configured background error rates, retried or failed over)."
)
print(f"Log items dropped by the background writer: {after['writer_dropped'] - before['writer_dropped']:.0f}.")
