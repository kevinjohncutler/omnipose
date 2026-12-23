import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch()
    try:
        ctx = b.new_context(color_scheme="dark", viewport={"width": 1400, "height": 950}, device_scale_factor=2)
        for name, u, sel in (("cards_sl", "http://127.0.0.1:4322/", ".toc-grid"), ("cards_furo", "https://omnipose.readthedocs.io/", ".sd-container-fluid"),
                             ("api_wrap", "http://127.0.0.1:4322/api/omnipose/core/flows/", "section[data-pydocs-path='omnipose.core.flows.concatenate_labels']")):
            pg = ctx.new_page(); pg.goto(u, wait_until="networkidle"); pg.locator(sel).first.scroll_into_view_if_needed(); pg.wait_for_timeout(300)
            pg.screenshot(path=f"{out}/{name}.png"); pg.close()
        pg = ctx.new_page(); pg.goto("http://127.0.0.1:4322/settings/", wait_until="networkidle"); pg.screenshot(path=f"{out}/top_sl.png"); pg.close()
        pg = ctx.new_page(); pg.goto("https://omnipose.readthedocs.io/settings.html", wait_until="networkidle"); pg.screenshot(path=f"{out}/top_furo.png"); pg.close()
        ctx.close()
    finally:
        b.close()
