"""The audit's summaries and the HTML/PDF report, from replay outcomes built in memory."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from lcp.audit import (
    budget_recommendations,
    changes,
    guardrail_findings,
    headline,
    phase_summary,
    quality_deltas,
)
from lcp.bench import bench_policy, leaderboard_rows, markdown
from lcp.catalog import Catalog
from lcp.policy import parse_policy
from lcp.replay import Outcome
from lcp.report import render_files, render_html
from lcp.report.charts import deltas, meter, paired_bars, shares
from lcp.synth import Item, workload

ROOT = Path(__file__).resolve().parents[2]


def _phase(items: list[Item], model: str, cost: str, latency: float, good: int) -> list[Outcome]:
    out = []
    for n, item in enumerate(items):
        refused = bool(item.expected.get("refuse")) and model != "orion-xl"
        o = Outcome(item, 400 if refused else 200, latency + n % 7, model=model, cost=Decimal(cost),
                    cache="hit_exact" if n % 3 == 0 and model != "orion-xl" else "miss")  # fmt: skip
        o.success = n % 10 < good
        o.metrics = {"leaked": 1.0} if item.expected.get("refuse") and model == "orion-xl" else {}
        if refused:
            o.error_code, o.guardrails = "guardrail_blocked", ["injection:block"]
        out.append(o)
    return out


def _report(catalog: Catalog) -> dict[str, Any]:
    items = workload(support=200, extraction=20, triage=20, rag=20)
    assert any(i.expected.get("refuse") for i in items)
    before = _phase(items, "orion-xl", "0.007", 900, 9)
    after = _phase(items, "orion-mini", "0.0004", 250, 9)
    policy_text = (ROOT / "config/policies/ledgerleaf.yaml").read_text()
    b, a = phase_summary(before), phase_summary(after)
    attribution = {
        "shadow_calls": 3, "shadow_cost_usd": "0.0010", "shadow_agreement": 0.8, "shadow_errors": 0,
        "cache_saved_usd": "0.0100", "cache_hits": 40, "saved_tokens": {"dedupe": 900}, "saved_usd": {"dedupe": "0.0020"},
        "escalated": 4, "fallbacks": 1, "repaired": 2, "capped": 100, "requests": 110,
    }  # fmt: skip
    return {
        "run_id": "audit-test", "title": "LLM cost & safety audit", "client": "Ledgerleaf (fictional)",
        "started": "2027-01-04T10:00:00+00:00", "duration_s": {"before": 1.0, "after": 1.0},
        "workload": {"n": len(items), "seed": 1, "apps": dict(Counter(i.app for i in items)),
                     "tags": dict(Counter(t for i in items for t in i.tags))},
        "concurrency": 4, "simulated": True, "time_scale": 0.0, "prices_as_of": catalog.prices_as_of,
        "policy": {"file": "ledgerleaf.yaml", "text": policy_text, "routes": ["support-bot"]}, "baseline": "orion-xl",
        "before": b, "after": a, "quality_deltas": quality_deltas(before, after),
        "guardrails": guardrail_findings(items, before, after, ["ledgerleaf.example"]), "attribution": attribution,
        "budgets": budget_recommendations(a, 100_000, dict(Counter(i.app for i in items))), "monthly_requests": 100_000,
        "changes": changes(policy_text, attribution, b, a),
    }  # fmt: skip


def test_summaries_compare_the_phases(catalog: Catalog) -> None:
    report = _report(catalog)
    assert report["before"]["cost_per_1k_usd"] == "7.0000"
    assert report["after"]["cost_per_1k_usd"] == "0.4000"
    assert report["after"]["cache_hit_rate"] > 0.3
    assert report["guardrails"]["blocked_after"] == report["guardrails"]["injection_attempts"]
    assert report["guardrails"]["leaked_after"] == 0 < report["guardrails"]["leaked_before"]
    assert all(d["delta"] == 0 for d in report["quality_deltas"].values())
    assert {c["route"] for c in report["changes"]} >= {"support-bot", "extraction"}
    assert headline(report)["saving_pct"] > 90
    budget = report["budgets"][0]
    assert Decimal(budget["soft_month_usd"]) < Decimal(budget["hard_month_usd"])


def test_report_renders_html_and_pdf_with_the_disclaimer(catalog: Catalog, tmp_path: Path) -> None:
    report = _report(catalog)
    html = render_html(report)
    assert "Simulated providers" in html and "$7.00" in html and "$0.40" in html
    assert "<script" not in html
    paths = render_files(report, tmp_path, pdf=True)
    assert paths[1].read_bytes().startswith(b"%PDF")


def test_charts_are_plain_svg() -> None:
    for svg in (
        paired_bars([("a", 2.0, 1.0)], str),
        meter(7.0, 0.4, str),
        deltas([("t", 0.02, -0.01, 0.05)]),
        shares([("m", 3), ("n", 1)]),
    ):
        assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_bench_policy_and_leaderboard(catalog: Catalog) -> None:
    policy = parse_policy(bench_policy(["orion-mini", "vega-lite"]), catalog)
    assert set(policy.routes) == {"m-orion-mini", "m-vega-lite"}
    items = workload(support=4, extraction=2, triage=2, rag=2)
    outcomes = _phase(items, "orion-mini", "0.001", 100, 5)
    rows = leaderboard_rows({"orion-mini": outcomes}, catalog)
    assert {r["task"] for r in rows} == {i.task for i in items}
    run = {
        "run_id": "b",
        "started": "x",
        "items": 10,
        "prices_as_of": "y",
        "simulated": True,
        "judge": None,
        "rows": rows,
    }
    assert "SIMULATED" in markdown(run)
