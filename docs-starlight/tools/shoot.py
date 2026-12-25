import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]
LIVE, NEW = "https://omnipose.readthedocs.io", "http://127.0.0.1:4322"
pairs = [  # name, live url, starlight url, selector to scroll into view (or None)
    ("home", f"{LIVE}/", f"{NEW}/", None, None),
    ("settings", f"{LIVE}/settings.html", f"{NEW}/settings/", None, None),
    ("ncolor", f"{LIVE}/ncolor.html", f"{NEW}/ncolor/", None, None),
    ("ncolor-code", f"{LIVE}/ncolor.html", f"{NEW}/ncolor/", "div.cell", ".expressive-code"),
    ("api", f"{LIVE}/api/api/cellpose_omni.dynamics.masks_to_flows.html", f"{NEW}/api/omnipose/core/flows/", None, None),
]
with sync_playwright() as p:
    b = p.chromium.launch()
    try:
        for scheme in ("light", "dark"):
            ctx = b.new_context(color_scheme=scheme, viewport={"width": 1400, "height": 950}, device_scale_factor=2)
            for name, live, new, sel_live, sel_new in pairs:
                for tag, u, sel in (("furo", live, sel_live), ("starlight", new, sel_new)):
                    pg = ctx.new_page()
                    pg.goto(u, wait_until="networkidle", timeout=60000)
                    if sel:
                        pg.locator(sel).first.scroll_into_view_if_needed()
                        pg.evaluate("window.scrollBy(0, -80)")
                    pg.wait_for_timeout(300)
                    pg.screenshot(path=f"{out}/{name}_{tag}_{scheme}.png")
                    pg.close()
            ctx.close()
    finally:
        b.close()
