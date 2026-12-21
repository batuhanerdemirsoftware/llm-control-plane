"""`lcp bench` and `lcp audit` against the in-process gateway, and the CLI's offline commands."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from lcp.audit import audit_async
from lcp.bench import bench_async
from lcp.catalog import Catalog
from lcp.cli import main
from lcp.report import render_files

from ..conftest import PEPPER, ROOT, Harness

pytestmark = pytest.mark.anyio


async def test_bench_publishes_scores_the_router_uses(harness: Harness, catalog: Catalog, tmp_path: Path) -> None:
    transport = httpx.ASGITransport(app=harness.app)
    run = await bench_async(
        "http://gateway", harness.admin_url, PEPPER, catalog, ROOT / "data/bench", tmp_path,
        models=["orion-mini", "vega-lite"], limit=6, concurrency=4, judge="orion-mini", transport=transport,
    )  # fmt: skip
    assert run["simulated"] and run["items"] == 30
    assert {(r["model"], r["task"]) for r in run["rows"]} >= {("orion-mini", "extraction"), ("vega-lite", "rag")}
    assert all(0 <= r["ci_low"] <= r["success"] <= r["ci_high"] <= 1 for r in run["rows"])
    assert any(r["judge"] is not None for r in run["rows"])
    assert (tmp_path / f"{run['run_id']}.md").read_text().startswith("# Model leaderboard")
    stored = harness.sql("select count(*) from lcp.quality_scores where run_id = %s", run["run_id"])
    assert stored == [(len(run["rows"]),)]
    revoked = harness.sql(
        "select count(*) from lcp.api_keys where tenant_id = %s and revoked_at is null", run["run_id"]
    )
    assert revoked == [(0,)]  # the temporary tenant's key is revoked at the end


async def test_audit_replays_before_and_after_and_writes_the_report(
    harness: Harness, catalog: Catalog, tmp_path: Path
) -> None:
    report = await audit_async(
        "http://gateway", harness.admin_url, PEPPER, catalog, ROOT / "config/policies/ledgerleaf.yaml",
        ROOT / "config/policies/audit-baseline.yaml", tmp_path, limit=80, concurrency=4,
        transport=httpx.ASGITransport(app=harness.app), settle=harness.flush,
    )  # fmt: skip
    before, after = report["before"], report["after"]
    assert before["models"] == {"orion-xl": before["ok"]}
    assert float(after["cost_per_1k_usd"]) < float(before["cost_per_1k_usd"])
    assert report["attribution"]["requests"] == after["ok"]
    assert report["guardrails"]["pii_requests"] > 0
    assert report["simulated"] is True
    target = tmp_path / report["run_id"]
    assert json.loads((target / "report.json").read_text())["run_id"] == report["run_id"]
    html, pdf = render_files(report, target, pdf=False)[0], None
    assert "Cost per 1,000 requests" in html.read_text() and pdf is None


def test_cli_offline_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["synth", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "bench/rag.jsonl").exists() and (tmp_path / "workload/sample.jsonl").exists()
    assert "workload: 1000" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["no-such-command"])
