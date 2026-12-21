"""Quick design review: sign in through the local IdP and screenshot admin pages (development helper)."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ADMIN = "http://127.0.0.1:8761"
out = Path("/out")
users = json.loads(Path("/idp/oidc-users.json").read_text())
email = sys.argv[1]
pages = sys.argv[2:]
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
    page.goto(f"{ADMIN}/login")
    page.get_by_role("button", name="Continue with single sign-on").click()
    page.select_option("#email", email)
    page.fill("#password", users[email])
    page.get_by_role("button", name="Sign in").click()
    try:
        page.wait_for_url(f"{ADMIN}/", timeout=10000)
    except Exception:
        print("at", page.url)
        print(page.content()[:1500])
        page.screenshot(path=str(out / "fail.png"))
        raise
    for i, path in enumerate(pages):
        page.goto(ADMIN + path)
        page.screenshot(path=str(out / f"review-{i}.png"), full_page="full" in sys.argv[0:1] or True)
        print(path, "ok")
    browser.close()
