"""Render an audit's `report.json` as a self-contained HTML page and an A4 PDF (WeasyPrint).

The renderer only formats numbers the audit measured; the few it derives (per-1,000 conversions, the share of
the saving left after the measured techniques) are computed here, in plain sight, and labelled as derived.
"""

from __future__ import annotations

import base64
from decimal import Decimal
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from lcp.report import charts

HERE = Path(__file__).parent
APPS = {
    "support": "Support bot",
    "extraction": "Invoice extraction",
    "triage": "Ticket triage",
    "rag": "Handbook assistant",
}
TASKS = {
    "chat": "Support answers",
    "extraction": "Invoice fields",
    "classification": "Ticket labels",
    "rag": "Handbook answers",
}
TECHNIQUES = {"dedupe": "Repeated instructions removed", "trim": "Long histories trimmed"}


def _usd(value: float | Decimal, places: int = 2) -> str:
    return f"${float(value):,.{places}f}"


def _fonts_css() -> str:
    faces = []
    for path in sorted((HERE / "fonts").glob("archivo-*.woff2")):
        _, subset_weight = path.stem.split("-", 1)
        parts = path.stem.split("-")
        weight, style = parts[-2], parts[-1]
        subset = "latin-ext" if "latin-ext" in subset_weight else "latin"
        rng = (
            "U+0100-024F, U+1E00-1EFF, U+20A0-20CF"
            if subset == "latin-ext"
            else "U+0000-00FF, U+2000-206F, U+20AC, U+2190-21FF, U+2212"
        )
        data = base64.b64encode(path.read_bytes()).decode()
        faces.append(
            f"@font-face {{ font-family: Archivo; font-weight: {weight}; font-style: {style}; "
            f"src: url(data:font/woff2;base64,{data}) format('woff2'); unicode-range: {rng}; }}"
        )
    return "\n".join(faces)


def context(report: dict[str, Any]) -> dict[str, Any]:
    """Everything the template shows, formatted."""
    before, after, n = report["before"], report["after"], report["workload"]["n"]
    cost_b, cost_a = Decimal(before["cost_per_1k_usd"]), Decimal(after["cost_per_1k_usd"])
    saving_pct = float((1 - cost_a / cost_b) * 100) if cost_b else 0.0
    apps = [a for a in APPS if a in before["apps"] and a in after["apps"]]
    attribution = report["attribution"]
    per_1k = Decimal(1000) / n
    total_saving = (Decimal(before["cost_usd"]) - Decimal(after["cost_usd"])) * per_1k
    measured = {
        "Exact and semantic cache hits": Decimal(attribution["cache_saved_usd"]) * per_1k,
        **{TECHNIQUES[k]: Decimal(v) * per_1k for k, v in attribution["saved_usd"].items() if k in TECHNIQUES},
    }
    remainder = total_saving - sum(measured.values(), Decimal(0))
    quality = []
    for task, name in TASKS.items():
        d = report["quality_deltas"].get(task)
        if not d or not d["n"]:
            continue
        qb, qa = before["quality"][task], after["quality"][task]
        significant = d["ci_low"] > 0 or d["ci_high"] < 0
        quality.append({
            "name": name, "n": d["n"], "before": qb, "after": qa, "delta": d,
            "verdict": ("better" if d["delta"] > 0 else "worse") if significant else "no measurable change",
        })  # fmt: skip
    guard = report["guardrails"]
    simulated = report["simulated"]
    return {
        "r": report,
        "fonts_css": _fonts_css(),
        "css": (HERE / "report.css").read_text(),
        "simulated": simulated,
        "cost_b": _usd(cost_b),
        "cost_a": _usd(cost_a),
        "saving_pct": saving_pct,
        "meter": charts.meter(float(cost_b), float(cost_a), lambda v: _usd(v)),
        "cost_chart": charts.paired_bars(
            [
                (APPS[a], float(before["apps"][a]["cost_per_1k_usd"]), float(after["apps"][a]["cost_per_1k_usd"]))
                for a in apps
            ],
            lambda v: _usd(v),
        ),
        "latency_chart": charts.paired_bars(
            [(q, before["latency"][q], after["latency"][q]) for q in ("p50", "p95", "p99")], lambda v: f"{v:,.0f} ms"
        ),
        "app_p95_chart": charts.paired_bars(
            [(APPS[a], before["apps"][a]["latency"]["p95"], after["apps"][a]["latency"]["p95"]) for a in apps],
            lambda v: f"{v:,.0f} ms",
        ),
        "quality": quality,
        "quality_chart": charts.deltas(
            [(q["name"], q["delta"]["delta"], q["delta"]["ci_low"], q["delta"]["ci_high"]) for q in quality]
        ),
        "mix_chart": charts.shares(list(after["models"].items())),
        "apps": [{"key": a, "name": APPS[a], "before": before["apps"][a], "after": after["apps"][a]} for a in apps],
        "attribution_rows": [(k, _usd(v, 4)) for k, v in measured.items()],
        "remainder": _usd(remainder, 4),
        "total_saving": _usd(total_saving, 4),
        "guard": guard,
        "attribution": attribution,
        "usd": _usd,
    }


def render_html(report: dict[str, Any]) -> str:
    """The report as one self-contained HTML document (fonts and styles inline)."""
    env = Environment(
        loader=FileSystemLoader(HERE),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("template.html.j2").render(**context(report))


def render_files(report: dict[str, Any], target: Path, pdf: bool = True) -> list[Path]:
    """Write report.html (and report.pdf) next to report.json."""
    html = render_html(report)
    written = [target / "report.html"]
    written[0].write_text(html)
    if pdf:
        import logging

        from weasyprint import HTML

        logging.getLogger("weasyprint").setLevel(logging.WARNING)
        logging.getLogger("fontTools").setLevel(logging.WARNING)

        HTML(string=html, base_url=str(HERE)).write_pdf(target / "report.pdf")
        written.append(target / "report.pdf")
    return written
