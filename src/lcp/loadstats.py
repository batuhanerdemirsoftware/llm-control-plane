"""Print the gateway's own counters the load test reports (`python -m lcp.loadstats`, inside the gateway container).

Reads `/metrics` with the token from the keys volume and prints JSON: fallbacks, provider errors by provider and
status, dropped log items, and the gateway-overhead histogram's buckets.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families


def collect(url: str, token: str) -> dict[str, object]:
    """The counters as a dictionary."""
    request = urllib.request.Request(url, headers={"authorization": f"Bearer {token}"})  # noqa: S310 - local URL
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
        text = response.read().decode()
    out: dict[str, object] = {"fallbacks": 0.0, "provider_errors": {}, "writer_dropped": 0.0, "overhead_buckets": {}}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == "lcp_fallbacks_total":
                out["fallbacks"] = float(out["fallbacks"]) + sample.value  # type: ignore[arg-type]
            elif sample.name == "lcp_provider_errors_total":
                key = f"{sample.labels['provider']} {sample.labels['status']}"
                errors: dict[str, float] = out["provider_errors"]  # type: ignore[assignment]
                errors[key] = errors.get(key, 0.0) + sample.value
            elif sample.name == "lcp_writer_dropped":  # a gauge: the writer's running count
                out["writer_dropped"] = sample.value
            elif sample.name == "lcp_gateway_overhead_seconds_bucket":
                buckets: dict[str, float] = out["overhead_buckets"]  # type: ignore[assignment]
                buckets[sample.labels["le"]] = sample.value
    return out


if __name__ == "__main__":
    token = Path(os.environ.get("KEYS_DIR", "/keys"), "metrics-token").read_text().strip()
    print(json.dumps(collect("http://127.0.0.1:8000/metrics", token)))
