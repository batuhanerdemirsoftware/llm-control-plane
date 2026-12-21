"""`lcp bench`: score every chat model on the benchmark sets and publish the leaderboard.

Each model gets a route in a temporary tenant with no cache, no guardrails and no JSON repair, so the scores
are the model's own (through the gateway). Scores are deterministic (`lcp.evaluate`); an optional LLM judge
adds a secondary, clearly labelled signal. The results go to `lcp.quality_scores`, where the router's
`cheapest` and `fastest` strategies read them, and to `reports/bench-<run>.{json,md}`.

On the bundled simulator the quality numbers reflect the simulator's configured quality profiles: the run shows
the measuring and routing machinery, not the quality of any real model.
"""

from __future__ import annotations

import asyncio
import functools
import json
import secrets
import time
from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import psycopg

from lcp.catalog import Catalog
from lcp.evaluate import percentile, summarize
from lcp.replay import Outcome, provision, replay, retire
from lcp.synth import Item, read_items

TASKS = ("extraction", "classification", "rag", "summarization", "chat")
JUDGE_PROMPT = (
    "Classify whether the answer states the same facts as the reference.\nLabels:\n"
    "- correct: same facts matches agrees reference\n- incorrect: different wrong contradicts missing\n"
    "Answer with the label only."
)


def bench_policy(models: list[str]) -> str:
    """A policy with one plain route per model (`m-<model>`)."""
    lines = ["version_note: benchmark run", "guardrails:"]
    for field in ("pii_input", "injection", "secrets_input", "topics", "output_pii", "output_links", "canary",
                  "system_prompt_leak", "output_schema"):  # fmt: skip
        lines.append(f"  {field}: allow")
    lines.append("  injection_threshold: 1.0")
    lines.append("routes:")
    for model in models:
        lines.append(f"  m-{model}:")
        lines.append(f"    models: [{model}]")
        lines.append("    optimize: {enforce_schema: false}")
    return "\n".join(lines) + "\n"


def _route_for(key: str, route: str, _item: Item) -> tuple[str, str]:
    return key, route


def load_sets(root: Path, tasks: tuple[str, ...] = TASKS, limit: int | None = None) -> dict[str, list[Item]]:
    """The benchmark sets from `data/bench`."""
    return {t: read_items(root / f"{t}.jsonl")[:limit] for t in tasks}


async def _judge(
    base_url: str, key: str, judge: str, outcomes: list[Outcome], transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, float]:
    """Share of answers the judge model labels "correct", per item id (secondary signal only)."""
    items = []
    for o in outcomes:
        reference = json.dumps(o.item.expected, ensure_ascii=False)[:600]
        text = f"Text: Reference: {reference}\nAnswer: {o.text[:600]}"
        messages = [{"role": "user", "content": text}]
        items.append(
            Item(
                f"judge-{o.item.id}",
                "judge",
                "classification",
                JUDGE_PROMPT,
                messages,
                {"label": "correct"},
                max_tokens=5,
            )
        )
    judged = await replay(base_url, items, lambda _: (key, f"m-{judge}"), concurrency=16, transport=transport)
    return {o.item.id.removeprefix("judge-"): float(o.text.strip().lower().startswith("correct")) for o in judged}


def _per_1k(costs: list[Decimal]) -> str | None:
    return str((sum(costs, Decimal(0)) / len(costs) * 1000).quantize(Decimal("0.0001"))) if costs else None


def leaderboard_rows(by_model: dict[str, list[Outcome]], catalog: Catalog) -> list[dict[str, Any]]:
    """Per (model, task): success rate with its interval, metrics, cost per 1,000 requests and latency."""
    rows = []
    for model, outcomes in sorted(by_model.items()):
        by_task: dict[str, list[Outcome]] = defaultdict(list)
        for o in outcomes:
            by_task[o.item.task].append(o)
        for task, group in sorted(by_task.items()):
            summary = summarize([{"success": o.success, "metrics": o.metrics} for o in group])
            costs = [o.cost for o in group if o.cost is not None]
            latencies = [o.latency_ms for o in group if o.status == 200]
            rows.append({
                "model": model, "task": task, **summary,
                "errors": sum(1 for o in group if o.status != 200),
                "cost_per_1k_usd": _per_1k(costs),
                "p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95),
                "simulated": catalog.is_simulated(model),
                "judge": None,
            })  # fmt: skip
    return rows


def store_scores(admin_url: str, run_id: str, rows: list[dict[str, Any]]) -> None:
    """Publish the scores for the router."""
    with psycopg.connect(admin_url.replace("postgresql+psycopg://", "postgresql://")) as conn, conn.transaction():
        for r in rows:
            conn.execute(
                "insert into lcp.quality_scores (run_id, model, task, n, score, ci_low, ci_high, cost_per_1k_usd, "
                "p50_ms, p95_ms, simulated) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (run_id, r["model"], r["task"], r["n"], r["success"], r["ci_low"], r["ci_high"], r["cost_per_1k_usd"],
                 r["p50_ms"], r["p95_ms"], r["simulated"]),
            )  # fmt: skip
        conn.execute(
            "insert into lcp.audit_events (actor, kind, action, detail) values ('lcp bench', 'benchmark', 'published', "
            "jsonb_build_object('run_id', %s::text, 'rows', %s::int))",
            (run_id, len(rows)),
        )


def markdown(run: dict[str, Any]) -> str:
    """The leaderboard as Markdown."""
    lines = [
        f"# Model leaderboard - {run['run_id']}",
        "",
        f"{run['started']} - {run['items']} items per model - prices as of {run['prices_as_of']}"
        + (" - SIMULATED providers (fictional models)" if run["simulated"] else ""),
        "",
        "| Task | Model | Success | 95% CI | n | Cost / 1k req | p50 ms | p95 ms |"
        + (" LLM judge (secondary) |" if run["judge"] else ""),
        "|---|---|---|---|---|---|---|---|" + ("---|" if run["judge"] else ""),
    ]
    for r in sorted(run["rows"], key=lambda r: (r["task"], -r["success"], r["model"])):
        cost = f"${r['cost_per_1k_usd']}" if r["cost_per_1k_usd"] is not None else "n/a"
        judge = f" {r['judge']:.2f} |" if run["judge"] and r["judge"] is not None else (" - |" if run["judge"] else "")
        lines.append(
            f"| {r['task']} | {r['model']} | {r['success']:.2f} | {r['ci_low']:.2f}-{r['ci_high']:.2f} | {r['n']} | "
            f"{cost} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |{judge}"
        )
    return "\n".join(lines) + "\n"


def run_bench(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run the benchmark (blocking); see `bench_async`."""
    return asyncio.run(bench_async(*args, **kwargs))


async def bench_async(
    base_url: str,
    admin_url: str,
    pepper: str,
    catalog: Catalog,
    data_root: Path,
    out: Path,
    models: list[str] | None = None,
    limit: int | None = None,
    concurrency: int = 32,
    judge: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    publish: bool = True,
) -> dict[str, Any]:
    """Run the benchmark; returns the run summary (also written to `out`).

    With `publish`, the scores replace the leaderboard that `cheapest` and `fastest` routes read.
    """
    models = models or [
        m.name
        for m in catalog.models.values()
        if m.kind == "chat" and catalog.available(m.name) and m.name != "bench-echo"
    ]
    run_id = f"bench-{datetime.now(UTC):%Y%m%d%H%M%S}-{secrets.token_hex(2)}"
    tenant = run_id
    key = provision(
        admin_url,
        tenant,
        "benchmark run",
        bench_policy(sorted({*models, *([judge] if judge else [])})),
        pepper,
        "lcp bench",
    )
    sets = load_sets(data_root, limit=limit)
    items = [i for group in sets.values() for i in group]
    started = time.time()
    by_model: dict[str, list[Outcome]] = {}
    try:
        for model in models:
            pick = functools.partial(_route_for, key, f"m-{model}")
            by_model[model] = await replay(base_url, items, pick, concurrency, transport=transport)
        rows = leaderboard_rows(by_model, catalog)
        if judge:
            for model, outcomes in by_model.items():
                verdicts = await _judge(base_url, key, judge, [o for o in outcomes if o.status == 200], transport)
                for row in rows:
                    if row["model"] == model:
                        ids = [o.item.id for o in outcomes if o.item.task == row["task"] and o.item.id in verdicts]
                        row["judge"] = sum(verdicts[i] for i in ids) / len(ids) if ids else None
    finally:
        retire(admin_url, tenant, "lcp bench")
    if publish:
        store_scores(admin_url, run_id, rows)
    run = {
        "run_id": run_id, "started": datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1), "items": len(items), "models": models, "judge": judge,
        "prices_as_of": catalog.prices_as_of, "simulated": all(catalog.is_simulated(m) for m in models), "rows": rows,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_id}.json").write_text(json.dumps(run, indent=2, default=str))
    (out / f"{run_id}.md").write_text(markdown(run))
    return run
