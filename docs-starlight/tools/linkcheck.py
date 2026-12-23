import os, re, html, sys
from urllib.parse import unquote
os.chdir(sys.argv[1])
pages, ids = {}, {}
for d, _, fs in os.walk("."):
    for f in fs:
        if f.endswith(".html"):
            p = os.path.join(d, f)[1:]; u = p[:-10] if p.endswith("/index.html") else p
            t = open(os.path.join(d, f), encoding="utf-8").read(); pages[u or "/"] = t; ids[u or "/"] = set(re.findall(r'\sid="([^"]+)"', t))
bad, n = [], 0
for u, t in pages.items():
    if u.startswith("/404"): continue
    for h in re.findall(r'href="(/[^"]*|#[^"]*)"', t):
        h = html.unescape(h)
        if h.startswith(("//", "/_astro")) or h.endswith((".ico", ".css", ".js", ".png", ".svg", ".txt", ".md", ".inv", ".json", ".xml", ".pdf", ".jpg", ".gif")): continue
        n += 1; path, _, frag = h.partition("#"); path = path or u
        if not path.endswith("/"): path += "/"
        if path not in pages or (frag and unquote(frag) not in ids[path] and frag != "_top"): bad.append((u, h))
imgs = [(u, s) for u, t in pages.items() for s in re.findall(r'<img[^>]+src="(/[^"]+)"', t) if not os.path.exists("." + s.split("?")[0])]
print(f"{len(pages)} pages, {n} internal links, {len(bad)} broken links, {len(imgs)} missing images", bad[:5], imgs[:5])
