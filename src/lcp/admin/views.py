"""Formatting filters and small SVG charts for the admin templates (server-rendered, no JavaScript)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from html import escape
from typing import Any

from jinja2 import Environment
from markupsafe import Markup

from lcp.admin.dryrun import DryRun
from lcp.report.charts import AFTER, INK, MUTED, RULE

FONT = "Archivo, sans-serif"


def usd(value: Any, places: int = 2) -> str:
    """$1,234.56; small amounts keep more places so they do not read as zero."""
    if value is None:
        return "-"
    v = float(value)
    if 0 < abs(v) < 0.01 and places == 2:
        places = 4
    return f"${v:,.{places}f}"


def num(value: Any) -> str:
    """1,234."""
    return "-" if value is None else f"{float(value):,.0f}"


def ms(value: Any) -> str:
    """Milliseconds."""
    return "-" if value is None else f"{float(value):,.0f} ms"


def pct(value: Any, places: int = 1) -> str:
    """A share as a percentage."""
    return "-" if value is None else f"{float(value) * 100:.{places}f}%"


def when(value: Any) -> str:
    """UTC timestamp, minute precision."""
    if value is None:
        return "-"
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(moment, datetime):
        return str(moment)
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M")


def clock(value: Any) -> str:
    """UTC time of day with seconds, for lists of recent events."""
    return value.astimezone(UTC).strftime("%H:%M:%S") if isinstance(value, datetime) else "-"


def ago(value: datetime | None) -> str:
    """Relative time for 'last used'."""
    if value is None:
        return "never"
    seconds = (datetime.now(UTC) - value).total_seconds()
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{int(seconds // size)} {unit} ago"
    return "just now"


def series_chart(points: list[dict[str, Any]], bucket: str, width: int = 1280, height: int = 190) -> Markup:
    """Cost per hour or day as thin bars, with the peak labelled and a baseline."""
    if not points:
        return Markup("")
    top = max(float(p["cost"]) for p in points) or 1.0
    n = len(points)
    plot_h = height - 46
    step = width / max(n, 1)
    bar_w = max(2.0, min(18.0, step - 2))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Cost per {bucket}">'
    ]
    peak = max(range(n), key=lambda i: float(points[i]["cost"]))
    for i, p in enumerate(points):
        h = plot_h * float(p["cost"]) / top
        x = i * step + (step - bar_w) / 2
        y = plot_h - h + 22
        label = f"{when(p['t'])}: {usd(p['cost'])}, {num(p['requests'])} requests"
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(h, 1):.1f}" rx="1.5" fill="{AFTER}">'
            f"<title>{escape(label)}</title></rect>"
        )
        if i == peak:
            anchor = "end" if x > width * 0.8 else "start"
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" font-family="{FONT}" font-size="13" fill="{INK}" '
                f'text-anchor="{anchor}">{escape(usd(p["cost"]))}</text>'
            )
    parts.append(f'<line x1="0" y1="{plot_h + 22}" x2="{width}" y2="{plot_h + 22}" stroke="{RULE}"/>')
    fmt = {"minute": "%H:%M", "hour": "%m-%d %H:00"}.get(bucket, "%m-%d")
    for i in (0, n - 1) if n > 1 else (0,):
        t = points[i]["t"].astimezone(UTC).strftime(fmt)
        anchor = "start" if i == 0 else "end"
        x = 0 if i == 0 else width
        parts.append(
            f'<text x="{x}" y="{height - 4}" font-family="{FONT}" font-size="13" fill="{MUTED}" text-anchor="{anchor}">{t}</text>'
        )
    parts.append("</svg>")
    return Markup("".join(parts))  # noqa: S704 - numbers and escape()d labels only


def burn(row: dict[str, Any], width: int = 320) -> Markup:
    """A budget as a meter: used so far (bar), projected end of period (outline), soft limit (tick)."""
    used, projected = min(row["share"], 1.2), min(row["projected_share"], 1.2)
    scale = width / 1.2
    colour = "#B8245F" if row["share"] >= 1 else AFTER
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 22" role="img" aria-label="Budget use">']
    parts.append(f'<rect x="0" y="6" width="{scale:.1f}" height="10" rx="2" fill="#E3E6EB"/>')
    parts.append(
        f'<rect x="0" y="6" width="{max(projected * scale, 1):.1f}" height="10" rx="2" fill="none" stroke="{AFTER}" stroke-dasharray="3 2"/>'
    )
    parts.append(f'<rect x="0" y="6" width="{max(used * scale, 1):.1f}" height="10" rx="2" fill="{colour}"/>')
    if row.get("soft_share"):
        x = row["soft_share"] * scale
        parts.append(f'<line x1="{x:.1f}" y1="2" x2="{x:.1f}" y2="20" stroke="{INK}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{scale:.1f}" y1="0" x2="{scale:.1f}" y2="22" stroke="{INK}" stroke-width="2"/>')
    parts.append("</svg>")
    return Markup("".join(parts))  # noqa: S704 - numbers and escape()d labels only


def share_bar(value: float, top: float, width: int = 120) -> Markup:
    """An inline bar for table cells."""
    w = 0 if not top else max(1.0, width * value / top)
    return Markup(  # noqa: S704 - numbers only
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 8" width="{width}" height="8" aria-hidden="true">'
        f'<rect x="0" y="0" width="{w:.1f}" height="8" rx="1.5" fill="{AFTER}"/></svg>'
    )


def dry_run_view(result: DryRun) -> dict[str, Any]:
    """A JSON-safe summary of a dry-run for the session and the template."""
    return {
        "requests": result.requests,
        "no_route": result.no_route,
        "no_model": result.no_model,
        "changed": result.changed,
        "model_changes": [{"from": a, "to": b, "n": n} for (a, b), n in result.model_changes.most_common() if a != b][
            :12
        ],
        "unchanged": sum(n for (a, b), n in result.model_changes.items() if a == b),
        "actual_cost": str(result.actual_cost),
        "estimated_current": str(result.estimated_current),
        "estimated_cost": str(result.estimated_cost),
        "guardrail_changes": [
            {"rule": r, "from": a, "to": b, "n": n} for (r, a, b), n in result.guardrail_changes.most_common()
        ],
        "newly_blocked": result.newly_blocked,
        "no_longer_blocked": result.no_longer_blocked,
        "cache_changes": dict(result.cache_changes),
        "examples": [{**e, "id": str(e["id"])} for e in result.examples],
    }


def install(env: Environment) -> None:
    """Register the filters and globals."""
    env.filters.update(clock=clock, usd=usd, num=num, ms=ms, pct=pct, when=when, ago=ago, burn=burn)
    env.globals.update(series_chart=series_chart, share_bar=share_bar, Decimal=Decimal)
