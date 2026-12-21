"""Small static SVG charts for the audit report (no JavaScript: the report is printed by WeasyPrint).

Colours carry one job each: `before` (burnt ochre) and `after` (cobalt) identify the two phases, and every bar
is also labelled with its value, so identity never depends on colour alone. The pair passes the palette
validator of the dataviz method (lightness band, chroma floor, CVD separation, contrast on the paper colour).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape

BEFORE = "#A8601F"
AFTER = "#2A46C8"
INK = "#1B2130"
MUTED = "#5B6372"
RULE = "#D6D9DE"
PAPER = "#F5F6F3"
FONT = "Archivo, sans-serif"


def _svg(width: float, height: float) -> str:
    size = f'viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" height="{height:.0f}"'
    return f'<svg xmlns="http://www.w3.org/2000/svg" {size}>'


def _line(x1: float, y1: float, x2: float, y2: float, colour: str, width: float = 1.0, extra: str = "") -> str:
    ends = f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"'
    return f'<line {ends} stroke="{colour}" stroke-width="{width}"{extra}/>'


def _text(
    x: float, y: float, s: str, size: float = 9, anchor: str = "start", fill: str = INK, weight: int = 400
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def _bar(x: float, y: float, w: float, h: float, fill: str) -> str:
    w = max(w, 1.5)
    r = min(2.0, w / 2)
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:.1f}" fill="{fill}"/>'


def paired_bars(
    rows: Sequence[tuple[str, float, float]], fmt: Callable[[float], str], width: float = 470, label_w: float = 132
) -> str:
    """One row per category: a `before` bar above an `after` bar on a shared linear scale from zero."""
    bar_h, gap, row_gap = 10.0, 2.0, 13.0
    row_h = bar_h * 2 + gap + row_gap
    height = row_h * len(rows) + 4
    top = max((max(b, a) for _, b, a in rows), default=1.0) or 1.0
    plot_w = width - label_w - 64
    parts = [_svg(width, height)]
    for i, (label, before, after) in enumerate(rows):
        y = 2 + i * row_h
        parts.append(_text(0, y + bar_h + 4, label, 10.5, weight=500))
        for j, (value, colour) in enumerate(((before, BEFORE), (after, AFTER))):
            by = y + j * (bar_h + gap)
            w = plot_w * value / top
            parts.append(_bar(label_w, by, w, bar_h, colour))
            parts.append(_text(label_w + max(w, 1.5) + 4, by + bar_h - 1.5, fmt(value), 9.5, fill=INK if j else MUTED))
    parts.append(_line(label_w, 0, label_w, height - 2, RULE))
    parts.append("</svg>")
    return "".join(parts)


def meter(before: float, after: float, fmt: Callable[[float], str], width: float = 470) -> str:
    """The cover's meter strip: both phases on one scale, with the scale's tick marks."""
    height = 58
    left, plot_w = 0.0, width - 2
    top = max(before, after) or 1.0
    parts = [_svg(width, height)]
    for k in range(11):
        x = left + plot_w * k / 10
        tick = 7 if k % 5 == 0 else 4
        parts.append(_line(x, height - 14, x, height - 14 + tick, MUTED, 0.8))
    parts.append(_text(left, height - 1, fmt(0), 7.5, fill=MUTED))
    parts.append(_text(left + plot_w, height - 1, fmt(top), 7.5, anchor="end", fill=MUTED))
    parts.append(_bar(left, 4, plot_w * before / top, 12, BEFORE))
    parts.append(_bar(left, 22, plot_w * after / top, 12, AFTER))
    parts.append(_text(left + plot_w * after / top + 5, 32, f"after {fmt(after)}", 9, weight=700))
    parts.append(
        _text(left + plot_w * before / top - 5, 14, f"before {fmt(before)}", 9, anchor="end", fill=PAPER, weight=700)
    )
    parts.append("</svg>")
    return "".join(parts)


def deltas(rows: Sequence[tuple[str, float, float, float]], width: float = 470, label_w: float = 128) -> str:
    """Paired differences (percentage points) as dots with 95 % interval whiskers around a zero line."""
    row_h = 24.0
    height = row_h * len(rows) + 22
    extent = max((max(abs(lo), abs(hi)) for _, _, lo, hi in rows), default=0.05)
    extent = max(0.05, round(extent + 0.025, 2))
    plot_w = width - label_w - 70
    zero = label_w + plot_w / 2

    def x(v: float) -> float:
        return zero + plot_w / 2 * v / extent

    parts = [_svg(width, height)]
    parts.append(_line(zero, 0, zero, height - 16, MUTED, 0.8, ' stroke-dasharray="2 2"'))
    for v in (-extent, 0.0, extent):
        parts.append(
            _text(x(v), height - 4, f"{v * 100:+.0f} pt" if v else "no change", 9, anchor="middle", fill=MUTED)
        )
    for i, (label, mean, lo, hi) in enumerate(rows):
        cy = 10 + i * row_h
        parts.append(_text(0, cy + 3.5, label, 10.5, weight=500))
        parts.append(_line(x(lo), cy, x(hi), cy, INK, 1.4))
        for end in (lo, hi):
            parts.append(_line(x(end), cy - 4, x(end), cy + 4, INK, 1.4))
        parts.append(f'<circle cx="{x(mean):.1f}" cy="{cy}" r="4.2" fill="{AFTER}" stroke="{PAPER}" stroke-width="2"/>')
        parts.append(_text(label_w + plot_w + 8, cy + 3, f"{mean * 100:+.1f} pt", 10, weight=700))
    parts.append("</svg>")
    return "".join(parts)


def shares(rows: Sequence[tuple[str, int]], width: float = 470, label_w: float = 132) -> str:
    """One series of counts as thin bars with the count and share at the end (the routing mix)."""
    total = sum(n for _, n in rows) or 1
    top = max((n for _, n in rows), default=1) or 1
    row_h, bar_h = 17.0, 10.0
    plot_w = width - label_w - 70
    height = row_h * len(rows) + 2
    parts = [_svg(width, height)]
    for i, (label, n) in enumerate(rows):
        y = 2 + i * row_h
        w = plot_w * n / top
        parts.append(_text(0, y + bar_h, label, 10.5, weight=500))
        parts.append(_bar(label_w, y, w, bar_h, AFTER))
        parts.append(_text(label_w + max(w, 1.5) + 4, y + bar_h - 0.5, f"{n} ({n / total:.0%})", 9.5))
    parts.append("</svg>")
    return "".join(parts)
