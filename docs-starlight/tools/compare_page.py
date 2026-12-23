import base64, sys
S = sys.argv[1]; D = f"{S}/omni-shots"
def img(n): return "data:image/png;base64," + base64.b64encode(open(f"{D}/{n}.png","rb").read()).decode()
names = [("home","Home"),("settings","Settings"),("ncolor","N-color notebook"),("ncolor-code","N-color, first code cell"),("api","API page (live site is the old 1.x API)")]
rows = ""
for scheme in ("dark","light"):
    for k, label in names:
        rows += f'<h2>{label} <span>{scheme}</span></h2><div class=g><figure><img src="{img(f"{k}_furo_{scheme}")}"><figcaption>Furo (omnipose.readthedocs.io)</figcaption></figure><figure><img src="{img(f"{k}_starlight_{scheme}")}"><figcaption>Starlight trial</figcaption></figure></div>'
rows += f'<h2>Phone <span>light</span></h2><div class=g><figure><img style="max-width:390px" src="{img("ui_phone_light")}"><figcaption>Starlight trial, 390 px wide</figcaption></figure></div>'
html = f"""<!doctype html><meta charset=utf-8><title>Omnipose: Furo vs Starlight</title>
<style>:root{{color-scheme:light dark;--bg:#fafafa;--fg:#262626;--mut:#737373;--b:#d4d4d4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#171717;--fg:#e5e5e5;--mut:#a3a3a3;--b:#404040}}}}
body{{background:var(--bg);color:var(--fg);font:15px -apple-system,system-ui,sans-serif;margin:24px}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} img{{width:100%;border:1px solid var(--b);border-radius:6px}}
figure{{margin:0}} figcaption{{color:var(--mut);font-size:13px;margin-top:4px}} h2 span{{color:var(--mut);font-weight:400;font-size:14px}}
p{{color:var(--mut)}}</style>
<h1>Omnipose docs: Furo (live) vs Starlight (trial build)</h1>
<p>Live trial site: <a href="http://127.0.0.1:4322/">http://127.0.0.1:4322/</a>. The live Furo site still serves the old 1.x docs, so text differs; compare layout, colors, and behavior.</p>{rows}"""
open(f"{S}/omnipose_furo_vs_starlight.html","w").write(html)
