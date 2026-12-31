"""Exercise the new header: toggle cycles and persists, search opens from the sidebar, mobile bar works."""
import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]; U = "http://127.0.0.1:4322"
with sync_playwright() as p:
    b = p.chromium.launch()
    try:
        # desktop, system dark
        ctx = b.new_context(color_scheme="dark", viewport={"width": 1400, "height": 950}, device_scale_factor=2)
        pg = ctx.new_page(); pg.goto(U + "/", wait_until="networkidle")
        th = lambda: pg.evaluate("document.documentElement.dataset.theme")
        st = lambda: pg.evaluate("localStorage.getItem('starlight-theme')")
        print("desktop: header height", pg.evaluate("document.querySelector('.page > header').getBoundingClientRect().height"),
              "| search button in sidebar:", pg.locator(".kh-search button[data-open-modal]").is_visible(),
              "| logo visible:", pg.locator(".kh-title .site-title").is_visible(),
              "| github icon:", pg.locator("a[href*='github.com']").filter(has=pg.locator("svg")).count())
        print("start:", th(), repr(st()))
        pg.screenshot(path=f"{out}/ui_home_desktop_dark.png")
        pg.locator(".kh-toggle .theme-toggle").click(); print("after click 1:", th(), repr(st()))
        pg.screenshot(path=f"{out}/ui_home_desktop_light.png")
        pg.reload(wait_until="networkidle"); print("after reload:", th(), repr(st()))
        pg.locator(".kh-toggle .theme-toggle").click(); print("after click 2 (back to system):", th(), repr(st()))
        pg.locator(".kh-search button[data-open-modal]").click(); pg.wait_for_timeout(400)
        pg.keyboard.type("ncolor", delay=60); pg.wait_for_timeout(2000)
        print("search dialog open:", pg.locator("dialog[open]").count(), "| results:", pg.locator(".pagefind-ui__result").count())
        pg.screenshot(path=f"{out}/ui_search_desktop_dark.png")
        pg.keyboard.press("Escape")
        pg.goto(U + "/api/omnipose/core/flows/", wait_until="networkidle"); pg.screenshot(path=f"{out}/ui_api_desktop_dark.png")
        ctx.close()
        # phone
        ctx = b.new_context(color_scheme="light", viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True, has_touch=True)
        pg = ctx.new_page(); pg.goto(U + "/settings/", wait_until="networkidle")
        print("phone: header height", pg.evaluate("document.querySelector('.page > header').getBoundingClientRect().height"),
              "| top-bar search visible:", pg.locator(".kh-search button[data-open-modal]").is_visible(),
              "| toggle visible:", pg.locator(".kh-toggle .theme-toggle").is_visible())
        pg.screenshot(path=f"{out}/ui_phone_light.png")
        ctx.close()
    finally:
        b.close()
