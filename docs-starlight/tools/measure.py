"""Measure layout/typography on the live Furo site and the Starlight trial, same viewport."""
import json, sys
from playwright.sync_api import sync_playwright
JS = r"""
(sel) => {
  const out = {};
  const q = (k, s) => { const e = document.querySelector(s); if (!e) { out[k] = null; return; }
    const r = e.getBoundingClientRect(), c = getComputedStyle(e);
    out[k] = {x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
      color: c.color, bg: c.backgroundColor, fs: c.fontSize, fw: c.fontWeight, lh: c.lineHeight, ff: c.fontFamily.slice(0,40),
      border: c.borderTopWidth + ' ' + c.borderTopStyle + ' ' + c.borderTopColor, bb: c.borderBottomWidth + ' ' + c.borderBottomColor,
      radius: c.borderRadius, pad: c.padding, maxw: c.maxWidth}; };
  for (const [k, s] of Object.entries(sel)) q(k, s);
  return out;
}"""
F = {"logo": ".sidebar-logo", "sidebar": ".sidebar-drawer", "search": ".sidebar-search-container", "searchinput": ".sidebar-search",
     "h1": "article h1", "p": "article p", "strong": "article p strong, article li strong", "li": "article li",
     "caption": ".sidebar-tree .caption-text", "navlink": ".sidebar-tree .toctree-l1 > a", "content": "article",
     "grid": ".sd-container-fluid .sd-row, .sd-row", "card1": ".sd-card", "card1body": ".sd-card .sd-card-body",
     "cardlink": ".sd-card .toctree-l1 > a", "cardsub": ".sd-card .toctree-l2 > a", "cardcap": ".sd-card .caption-text", "h2": "article h2",
     "code": "article code.literal, article code"}
SL = {"logo": ".kh-title .site-title img", "sidebar": ".sidebar-pane", "search": ".kh-search", "searchinput": ".kh-search button[data-open-modal]",
      "h1": "h1#_top", "p": ".sl-markdown-content p", "strong": ".sl-markdown-content strong", "li": ".sl-markdown-content li",
      "caption": ".sidebar-content .top-level > li > details > summary .large", "navlink": ".sidebar-content a[href='/installation/']",
      "content": ".sl-markdown-content", "grid": ".toc-grid", "card1": ".toc-card", "card1body": ".toc-card ul", "cardlink": ".toc-card a",
      "cardsub": ".toc-card li li a", "cardcap": ".toc-card-title", "h2": ".sl-markdown-content h2", "code": ".sl-markdown-content code"}
out = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    try:
        for scheme in ("dark", "light"):
            ctx = b.new_context(color_scheme=scheme, viewport={"width": 1400, "height": 950})
            for site, base, sel in (("furo", "https://omnipose.readthedocs.io", F), ("starlight", "http://127.0.0.1:4322", SL)):
                for page in ("/", "/settings.html" if site == "furo" else "/settings/"):
                    pg = ctx.new_page(); pg.goto(base + page, wait_until="networkidle"); pg.wait_for_timeout(200)
                    out[f"{scheme}|{site}|{page}"] = pg.evaluate(JS, sel); pg.close()
            ctx.close()
        # Furo card grid detail
        ctx = b.new_context(color_scheme="dark", viewport={"width": 1400, "height": 950}); pg = ctx.new_page()
        pg.goto("https://omnipose.readthedocs.io/", wait_until="networkidle")
        out["furo_cards"] = pg.evaluate("""() => [...document.querySelectorAll('.sd-card')].map(e => { const r = e.getBoundingClientRect(), c = getComputedStyle(e);
            return {x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height), border: c.border, radius: c.borderRadius, bg: c.backgroundColor, shadow: c.boxShadow,
              cap: e.querySelector('.caption-text')?.textContent, items: [...e.querySelectorAll('.toctree-l1 > a')].map(a => a.textContent),
              subs: e.querySelectorAll('.toctree-l2').length, sub3: e.querySelectorAll('.toctree-l3').length}; })""")
        out["furo_cardsub_style"] = pg.evaluate("""() => { const a = document.querySelector('.sd-card .toctree-l2 > a'); const c = getComputedStyle(a); return {color: c.color, fs: c.fontSize, text: a.textContent}; }""")
        out["furo_card_html"] = pg.evaluate("() => document.querySelector('.sd-card').outerHTML.slice(0, 1500)")
        ctx.close()
    finally:
        b.close()
json.dump(out, open(sys.argv[1], "w"), indent=1)
