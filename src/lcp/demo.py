"""`lcp demo-traffic`: send the synthetic Ledgerleaf workload through the seeded demo keys at a steady rate.

It fills the admin UI's dashboards with real gateway traffic (each request is served, logged and audited like any
other); nothing is written to the database directly. The keys come from `<keys_dir>/demo-keys.json`.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx

from lcp.synth import workload

APP_KEYS = {
    "support": ("ledgerleaf/support-bot-prod", "support-bot"),
    "extraction": ("ledgerleaf/invoice-extractor", "extraction"),
    "triage": ("ledgerleaf/invoice-extractor", "ticket-triage"),
    "rag": ("ledgerleaf/handbook-assistant", "handbook-rag"),
}


async def run(base_url: str, keys_path: Path, minutes: float, rate: float, seed: int) -> Counter[int]:
    """Send requests for `minutes` at `rate` per second; returns the count per HTTP status."""
    keys = json.loads(keys_path.read_text())
    items = workload(seed=seed, support=3000, extraction=600, triage=400, rag=600)
    statuses: Counter[int] = Counter()
    pending: set[asyncio.Task[None]] = set()
    async with httpx.AsyncClient(base_url=base_url, timeout=120) as client:

        async def send(index: int) -> None:
            item = items[index % len(items)]
            key_name, route = APP_KEYS[item.app]
            try:
                response = await client.post(
                    "/v1/chat/completions",
                    json=item.body(route),
                    headers={"authorization": f"Bearer {keys[key_name]['key']}"},
                )
                statuses[response.status_code] += 1
            except httpx.HTTPError:
                statuses[0] += 1

        started = time.monotonic()
        index = 0
        while time.monotonic() - started < minutes * 60:
            task = asyncio.create_task(send(index))
            pending.add(task)
            task.add_done_callback(pending.discard)
            index += 1
            await asyncio.sleep(1 / rate)
        await asyncio.gather(*pending)
    return statuses
