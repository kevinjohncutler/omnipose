import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch()
    try:
        for scheme in ("dark", "light"):
            ctx = b.new_context(color_scheme=scheme, viewport={"width": 1400, "height": 1000}, device_scale_factor=2)
            for name, u in (("command", "http://127.0.0.1:4322/command/"), ("apiopen", "http://127.0.0.1:4322/api/omnipose/core/flows/")):
                pg = ctx.new_page(); pg.goto(u, wait_until="networkidle"); pg.wait_for_timeout(300)
                pg.screenshot(path=f"{out}/sidebar_{name}_{scheme}.png", clip={"x": 0, "y": 0, "width": 420, "height": 1000}); pg.close()
            ctx.close()
    finally:
        b.close()
