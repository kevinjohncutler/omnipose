"""Port the Omnipose Furo theme (conf.py palettes, custom.css, Pygments style) to Starlight.

  python theme.py <starlight_site_dir>
"""
import json, math, os, sys

SITE = sys.argv[1]
os.makedirs(f"{SITE}/src/styles", exist_ok=True)
os.makedirs(f"{SITE}/src/themes", exist_ok=True)

# conf.py: sinebow(42), colordict['sinebow%d' % i] = colors[i] = sinebow entry i+1 (angle i*2pi/42)
N = 42
sb = []
for i in range(N):
    a = i * 2 * math.pi / N
    rgb = [(math.cos(a + k * 2 * math.pi / 3) + 1) / 2 for k in range(3)]
    sb.append("#" + "".join(f"{round(v * 255):02x}" for v in rgb))
sb_vars = "\n".join(f"\t--sinebow{i}: {c};" for i, c in enumerate(sb))
sb_cls = "\n".join(f".sinebow{i} {{ color: var(--sinebow{i}) !important; }}" for i in range(N))

css = f"""/* Generated from Omnipose docs/conf.py + _static/custom.css. */
:root {{
{sb_vars}
	--omni-api-name: #f0147a;
	--omni-api-pre-name: #8f0ae5;
	--omni-api-keyword: #04a3d8;
	--omni-link-hover: #f0147acc;
}}

/* dark (Furo `dark` dict) */
:root {{
	--sl-color-black: #111111;            /* color-background-primary */
	--sl-color-white: #ffffff;            /* color-foreground-primary */
	--sl-color-gray-1: #e6e6e6;
	--sl-color-gray-2: #a0a0a0;           /* color-foreground-secondary */
	--sl-color-gray-3: #818181;           /* color-foreground-muted */
	--sl-color-gray-4: #5c5c5c;
	--sl-color-gray-5: #333333;           /* color-foreground-border */
	--sl-color-gray-6: #1c1c1c;
	--sl-color-accent-low: #30303030;
	--sl-color-accent: #666666;           /* color-brand-primary */
	--sl-color-accent-high: #ffffff;
	--sl-color-text-accent: var(--sinebow23);
	--sl-color-bg-nav: #111111;
	--sl-color-bg-sidebar: #111111;
	--sl-color-bg-inline-code: #30303030; /* color-inline-code-background */
	--sl-color-hairline: #333333;
	--sl-color-hairline-light: #333333;
	--omni-secondary-bg: #30303030;       /* color-background-secondary */
	--omni-toc-label: #818181; --omni-toc-link: #a0a0a0;  /* Furo toc-title / toc-item text, dark */
	--omni-admonition-bg: #181818;
	--omni-path-dot: #e6e6e6;
}}

/* light (Furo `light` dict) */
:root[data-theme='light'] {{
	--sl-color-black: #ffffff;
	--sl-color-white: #000000;
	--sl-color-gray-1: #181818;
	--sl-color-gray-2: #5a5a5a;
	--sl-color-gray-3: #646464;
	--sl-color-gray-4: #9a9a9a;
	--sl-color-gray-5: #dddddd;
	--sl-color-gray-6: #f2f2f2;
	--sl-color-gray-7: #f7f7f7;
	--sl-color-accent-low: #eeeeee99;
	--sl-color-accent: #000000;
	--sl-color-accent-high: #000000;
	--sl-color-text-accent: var(--sinebow23);
	--sl-color-bg-nav: #ffffff;
	--sl-color-bg-sidebar: #ffffff;
	--sl-color-bg-inline-code: #eeeeee99;
	--sl-color-hairline: #dddddd;
	--sl-color-hairline-light: #dddddd;
	--omni-secondary-bg: #eeeeee99;
	--omni-toc-label: #646464; --omni-toc-link: #5a5a5a;  /* light */
	--omni-admonition-bg: #eeeeee99;
	--omni-path-dot: #181818;
}}

{sb_cls}

/* links: sinebow23, no underline, pink hover (custom.css + shared dict) */
.sl-markdown-content a,
.sl-markdown-content a:visited {{ color: var(--sinebow23); text-decoration: none; }}
.sl-markdown-content a:hover {{ color: var(--omni-link-hover); }}

/* sidebar, Furo style: small gray uppercase captions for the top groups, no guide lines,
   nested groups look like links; per-page sinebow colors live in sidebar-colors.css */
.sidebar-content .top-level > li > details > summary .group-label .large {{
	font-size: var(--sl-text-sm); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; color: var(--sl-color-gray-3); }}
.sidebar-content ul ul li {{ border-inline-start: none !important; }}
.sidebar-content .top-level ul details > summary .group-label .large {{ font-size: var(--sl-text-sm); font-weight: 400; color: var(--sl-color-gray-2); }}
.sidebar-content details:has(> ul > li > a[href="/notebook/"]) > summary .group-label .large {{ color: var(--sinebow18); }}
.sidebar-content details:has(> ul > li > a[href="/api/omnipose/"]) > summary .group-label .large {{ color: var(--sinebow20); }}
/* sidebar: no highlight block on the current page */
.sidebar-content a[aria-current='page'],
.sidebar-content a[aria-current='page']:hover {{ background: transparent; font-weight: 700; color: var(--sl-color-white); }}

/* headings and tables (custom.css) */
.sl-markdown-content table th {{ font-weight: normal; }}
.sl-markdown-content table:not(.pyd-summary-table, .pyd-params) td:not(:first-child) {{ text-align: center; }}

/* API: Furo-sized member headings, pink names */
.pyd-member > .pyd-heading {{ font-size: var(--sl-text-xl); }}

.sl-markdown-content code {{ white-space: nowrap; }}
.sl-markdown-content pre code {{ white-space: pre; }}
/* phones: short code stays in one piece, code wider than the column wraps inside itself */
@media (max-width: 50rem) {{
	.sl-markdown-content :not(pre) > code {{ display: inline-block; max-width: 100%; white-space: normal; overflow-wrap: anywhere; }}
	.sl-markdown-content table:not([class]) :not(pre) > code {{ white-space: nowrap; }}
	.sl-markdown-content .pyd-summary-table th {{ min-width: 8rem; }}
}}

/* admonitions, Furo style: secondary background, 3 px accent rule, a title band tinted with the accent,
   13 px text */
.starlight-aside {{ background-color: var(--omni-secondary-bg); border-inline-start-width: 3px; border-radius: 0.2rem;
	padding: 0 0.5rem 0.5rem; font-size: 0.8125rem; line-height: 1.5;
	box-shadow: 0 0.2rem 0.5rem rgba(0, 0, 0, 0.05), 0 0 0.0625rem rgba(0, 0, 0, 0.1); }}
.starlight-aside__title {{ margin: 0 -0.5rem 0.5rem; padding: 0.4rem 0.5rem; gap: 0.5rem; font-size: 0.8125rem; font-weight: 500;
	line-height: 1.3; color: var(--sl-color-white);
	background: color-mix(in srgb, var(--sl-color-asides-border) 20%, transparent); }}
.starlight-aside__icon {{ color: var(--sl-color-asides-border); width: 1rem; height: 1rem; }}
.starlight-aside__content {{ margin-top: 0; }}
.starlight-aside--note {{ --sl-color-asides-text-accent: #00b0ff; --sl-color-asides-border: #00b0ff; }}
.starlight-aside--tip {{ --sl-color-asides-text-accent: #00c852; --sl-color-asides-border: #00c852; }}
.starlight-aside--caution {{ --sl-color-asides-text-accent: #ff9100; --sl-color-asides-border: #ff9100; }}
.starlight-aside--danger {{ --sl-color-asides-text-accent: #ff5252; --sl-color-asides-border: #ff5252; }}

/* code blocks: no box (custom.css clears .highlight); notebook input cells keep the secondary background */
.expressive-code .frame pre {{ background: transparent !important; border: none !important; border-radius: 3px; }}
.nb-input .expressive-code .frame pre {{ background: var(--omni-secondary-bg) !important; }}
.expressive-code .frame {{ box-shadow: none !important; }}
.expressive-code .frame.has-title .header, .expressive-code .frame.is-terminal .header {{ display: none; }}

/* notebook outputs: no background, no copy button (custom.css: div.cell_output .copybtn) */
.expressive-code:has(pre[data-language='text']) .copy {{ display: none; }}
.nb-img {{ display: block; margin: 0.75rem auto; max-width: 100%; }}

.nb-log pre {{ margin: 0; font-family: Menlo, 'DejaVu Sans Mono', Consolas, 'Courier New', monospace; line-height: normal;
	white-space: pre-wrap; overflow-wrap: anywhere; }}
/* a run of small figures from one cell */
.nb-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 10rem), 1fr)); gap: 0.75rem; }}
.sl-markdown-content .nb-grid > * {{ margin: 0; min-width: 0; }}

/* jump-to-anchor fade (custom.css :target) */
:target {{ animation: omni-fadeout 3s forwards; }}
@keyframes omni-fadeout {{ from {{ background-color: var(--omni-link-hover); }} to {{ background-color: transparent; }} }}

/* API pages (Furo color-api-*) */
.pyd-member-name {{ color: var(--omni-api-name); }}
.omnipose-path-seg {{ font-weight: 600; }}
.omnipose-path-dot {{ color: var(--omni-path-dot); }}

/* home page graphic, floated right like the old index.rst image (height 300px, no lightbox) */
.home-graphic {{ float: right; height: 300px; width: auto; margin: 0 0 1rem 1.5rem; cursor: default !important; }}
@media (max-width: 50rem) {{ .home-graphic {{ height: 180px; }} }}
.toc-grid {{ clear: both; }}

/* home page toctree cards: sphinx-design grid "1 1 2 2", cards with Furo's border, radius, and shadow */
.toc-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; align-items: start; margin-top: 1.5rem; }}
@media (max-width: 50rem) {{ .toc-grid {{ grid-template-columns: 1fr; }} }}
.toc-col {{ display: flex; flex-direction: column; gap: 0.5rem; }}
/* the grid's gap does the spacing; cancel Starlight's sibling margins inside it */
.sl-markdown-content .toc-grid > *, .sl-markdown-content .toc-col > *, .sl-markdown-content .toc-card > * {{ margin-top: 0; }}
.toc-card {{ border: 1px solid var(--sl-color-hairline); border-radius: 4px; background: var(--omni-secondary-bg);
	box-shadow: 0 3.2px 8px rgba(0,0,0,0.05), 0 0 1px rgba(0,0,0,0.1); padding: 1rem 1rem 0.75rem; }}
.sl-markdown-content .toc-card-title {{ margin: 0 0 0.5rem; font-size: var(--sl-text-sm); font-weight: 700; text-transform: uppercase; color: var(--sl-color-white); }}
.sl-markdown-content .toc-card ul {{ margin: 0; padding-left: 1.25rem; list-style: disc; }}
.sl-markdown-content .toc-card ul ul {{ list-style: circle; margin-top: 0; }}
.sl-markdown-content .toc-card ul ul ul {{ list-style: square; }}
.sl-markdown-content .toc-card li {{ margin: 0.1rem 0 0; }}
.sl-markdown-content .toc-card li li a {{ color: var(--sl-color-white); }}

/* click-to-zoom lightbox (custom.js) */
.omni-lightbox {{ position: fixed; inset: 0; z-index: 1000; display: flex; align-items: center; justify-content: center;
	background: rgba(0, 0, 0, 0.8); -webkit-backdrop-filter: blur(3px); backdrop-filter: blur(3px);  /* custom.js */
	cursor: zoom-out; overflow: hidden; touch-action: none; overscroll-behavior: contain; }}
.omni-lightbox img {{ max-width: 100%; max-height: 100%; transform-origin: 0 0; cursor: grab; touch-action: none; user-select: none; }}
.omni-lightbox img:active {{ cursor: grabbing; }}
.sl-markdown-content img {{ cursor: zoom-in; }}
.omni-zoom-close {{ position: absolute; top: max(0.75rem, env(safe-area-inset-top)); right: 0.75rem; z-index: 2; width: 2.75rem; height: 2.75rem;
	display: grid; place-items: center; padding: 0; border: 0; border-radius: 50%; background: rgba(40, 40, 40, 0.8); color: #ffffff; cursor: pointer; }}
"""
open(f"{SITE}/src/styles/omnipose.css", "w").write(css)

# Pygments CustomStyle -> TextMate/Shiki theme. Comments: italic only; Name: bold.
tok = [
    (["comment", "punctuation.definition.comment"], {"fontStyle": "italic"}),
    (["keyword", "keyword.control", "storage.type", "storage.modifier"], {"foreground": "#04a3d8"}),
    (["keyword.control.import", "keyword.control.from"], {"foreground": "#f0147a"}),
    (["constant.language"], {"foreground": "#04a3d8"}),
    (["keyword.operator.logical", "keyword.operator.in", "keyword.operator.is"], {"foreground": "#6322f9"}),
    (["keyword.operator", "punctuation", "meta.brace"], {"foreground": "#888888"}),
    (["constant.numeric"], {"foreground": "#06dd9c"}),
    (["string", "string.quoted", "string.quoted.docstring"], {"foreground": "#c8b600"}),
    (["constant.character.escape"], {"foreground": "#06dd9c"}),
    (["entity.name.function"], {"foreground": "#ff0000"}),
    (["variable", "support.function", "support.type", "entity.name", "meta.function-call.generic",
      "variable.parameter", "variable.language.special.self", "entity.name.type.class"], {"fontStyle": "bold"}),
    (["invalid"], {"foreground": "#960050", "background": "#1e0010"}),
]
for mode, fg, bg in (("dark", "#ffffff", "#1d1d1d"), ("light", "#000000", "#f6f6f6")):
    theme = {"name": f"omnipose-{mode}", "type": mode,
             "colors": {"editor.background": bg, "editor.foreground": fg},
             "tokenColors": [{"scope": s, "settings": st} for s, st in tok]}
    json.dump(theme, open(f"{SITE}/src/themes/omnipose-{mode}.json", "w"), indent=1)
print("theme written")
