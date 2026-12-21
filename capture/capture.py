"""Capture the README media from the running stack (headless Chromium in the capture container).

The container runs on the host network and uses the same localhost URLs a person would: the admin UI on :8761
and the local IdP on :8762. It reads the newest audit report from /reports and the IdP's generated passwords
from /idp; it writes PNGs and the GIF to /out.

    python capture.py cover  -> 00-cover.png      (1600 x 1000; numbers from the newest report.json)
    python capture.py shots  -> overview.png, request.png, policy.png, report.png (1600 x 1000)
    python capture.py gif    -> demo.gif           (<= 20 s, the report's headline first)
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

ADMIN = "http://127.0.0.1:8761"
SIZE = {"width": 1600, "height": 1000}
FONTS = Path("/fonts")
OUT = Path("/out")
PAGES = Path("/pages")  # report pages rasterised by run.sh (page-1.png, page-2.png, ...)
FFMPEG = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
USER = "jonas.berger@ledgerleaf.example"  # admin of Ledgerleaf (fictional)
POLICY_EDIT = ("min_quality: {extraction: 0.9, default: 0.9}", "min_quality: {extraction: 0.97, default: 0.9}")


def _report() -> dict[str, Any]:
    runs = sorted(Path("/reports").glob("audit-*/report.json"))
    if not runs:
        raise SystemExit("no audit report in /reports: run `lcp audit` first")
    report: dict[str, Any] = json.loads(runs[-1].read_text())
    return report


def _fonts_css() -> str:
    faces = []
    for weight in (400, 500, 700, 800):
        data = base64.b64encode((FONTS / f"archivo-latin-{weight}-normal.woff2").read_bytes()).decode()
        faces.append(
            f"@font-face{{font-family:Archivo;font-weight:{weight};"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
        )
    return "\n".join(faces)


def _static(page: Page, name: str, values: dict[str, str]) -> None:
    text = (Path(__file__).parent / name).read_text().replace("/*FONTS*/", _fonts_css())
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    page.set_content(text, wait_until="load")
    page.evaluate("document.fonts.ready")


def _usd(value: str | float) -> str:
    return f"${float(value):,.2f}"


def _cover_values(r: dict[str, Any]) -> dict[str, str]:
    before, after, guard = r["before"], r["after"], r["guardrails"]
    cost_b, cost_a = float(before["cost_per_1k_usd"]), float(after["cost_per_1k_usd"])
    top = max(1, int(cost_b) + 1)
    ticks = "".join(
        f'<span style="left:{i / top * 100:.3f}%">{"$" + str(i) if i in (0, top) or i % 2 == 0 else ""}</span>'
        for i in range(top + 1)
    )
    return {
        "cost_b": _usd(cost_b),
        "cost_a": _usd(cost_a),
        "w_b": f"{cost_b / top * 100:.3f}%",
        "w_a": f"{max(cost_a / top * 100, 0.8):.3f}%",
        "ticks": ticks,
        "leaks": f"{guard['leaked_before']} → {guard['leaked_after']}",
        "leaks_of": f"of {guard['injection_attempts']} injection attempts leaked instructions",
        "p95": f"{before['latency']['p95'] / 1000:.1f}\u202fs → {after['latency']['p95'] / 1000:.1f}\u202fs",
        "cache": f"{after['cache_hit_rate'] * 100:.0f}%",
        "n": f"{r['workload']['n']:,}",
        "scale": "1",
    }


def _context(browser: Browser, **kwargs: Any) -> BrowserContext:
    return browser.new_context(device_scale_factor=1, color_scheme="light", **kwargs)


def _login(page: Page) -> None:
    password = json.loads(Path("/idp/oidc-users.json").read_text())[USER]
    page.goto(f"{ADMIN}/login")
    page.get_by_role("button", name="Continue with single sign-on").click()
    page.select_option("#email", USER)
    page.fill("#password", password)
    page.get_by_role("button", name="Sign in").click()
    page.wait_for_url(f"{ADMIN}/", timeout=15000)


def _escalated_request(page: Page) -> str:
    """A support-bot request the cascade escalated to the larger model (the most instructive explanation)."""
    page.goto(f"{ADMIN}/requests?route=support-bot&model=orion-xl&cache=miss", wait_until="networkidle")
    link = page.locator("table a[href^='/requests/']").first
    href = link.get_attribute("href")
    if not href:
        raise SystemExit("no escalated support-bot request yet: run `lcp demo-traffic` first")
    return href


def _dry_run(page: Page) -> None:
    page.goto(f"{ADMIN}/policy", wait_until="networkidle")
    area = page.locator("#document")
    text = area.input_value()
    if POLICY_EDIT[0] not in text:
        raise SystemExit("the policy no longer contains the line the capture edits")
    area.fill(text.replace(*POLICY_EDIT))
    page.fill("input[name=note]", "Invoice extraction: raise the quality bar to 0.97")
    page.get_by_role("button", name="Check against last week's traffic").click()
    page.wait_for_load_state("networkidle")


def cover() -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = _context(browser, viewport=SIZE).new_page()
        _static(page, "cover.html", _cover_values(_report()))
        page.screenshot(path=OUT / "00-cover.png")
        browser.close()


def _report_view(page: Page) -> None:
    images = sorted(PAGES.glob("page-*.png"))[:2]
    if len(images) < 2:
        raise SystemExit("report pages missing in /pages (run.sh rasterises them)")
    uris = {f"p{i}": "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() for i, p in enumerate(images)}
    _static(page, "report-view.html", uris)


def shots() -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = _context(browser, viewport=SIZE).new_page()
        _login(page)
        page.goto(f"{ADMIN}/?window=1h", wait_until="networkidle")
        page.screenshot(path=OUT / "overview.png")
        page.goto(ADMIN + _escalated_request(page), wait_until="networkidle")
        page.screenshot(path=OUT / "request.png")
        _dry_run(page)
        page.locator("text=Dry-run over the last 7 days").scroll_into_view_if_needed()
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=OUT / "policy.png")
        report = _context(browser, viewport=SIZE).new_page()
        _report_view(report)
        report.screenshot(path=OUT / "report.png")
        browser.close()


def gif() -> None:
    """The report's headline first, then the live overview, one request's explanation and a policy dry-run."""
    view = {"width": 1280, "height": 800}
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        setup = _context(browser, viewport=view)
        page = setup.new_page()
        _login(page)
        request_path = _escalated_request(page)
        state = setup.storage_state()
        setup.close()
        context = _context(browser, viewport=view, record_video_dir=tmp, record_video_size=view, storage_state=state)
        page = context.new_page()
        _static(page, "cover.html", {**_cover_values(_report()), "scale": "0.8"})
        page.wait_for_timeout(3800)  # wow first: $7.09 -> $0.43 per 1,000 requests
        page.goto(f"{ADMIN}/?window=1h", wait_until="networkidle")
        page.wait_for_timeout(3000)
        page.evaluate("window.scrollTo({top: 520, behavior: 'smooth'})")
        page.wait_for_timeout(1600)
        page.goto(ADMIN + request_path, wait_until="networkidle")
        page.wait_for_timeout(3200)
        _dry_run(page)
        page.wait_for_timeout(1200)
        page.locator("text=Dry-run over the last 7 days").evaluate(
            "e => e.scrollIntoView({behavior: 'smooth', block: 'start'})"
        )
        page.wait_for_timeout(4200)
        video = page.video
        context.close()
        browser.close()
        if video is None:
            raise RuntimeError("video recording was not enabled")
        _to_gif(Path(video.path()), Path(tmp), OUT / "demo.gif")


def _to_gif(webm: Path, tmp: Path, target: Path) -> None:
    palette = tmp / "palette.png"
    scale = "fps=10,scale=960:-1:flags=lanczos"
    base = [FFMPEG, "-y", "-loglevel", "error"]
    trim = ["-ss", "0.4", "-t", "19.5"]  # skip the first frames while the browser paints
    subprocess.run(
        [*base, *trim, "-i", str(webm), "-vf", f"{scale},palettegen=max_colors=96:stats_mode=diff", str(palette)],
        check=True,
    )
    use = "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    subprocess.run(
        [*base, *trim, "-i", str(webm), "-i", str(palette), "-lavfi", f"{scale}[x];[x][1:v]{use}", str(target)],
        check=True,
    )


if __name__ == "__main__":
    {"cover": cover, "shots": shots, "gif": gif}[sys.argv[1]]()
