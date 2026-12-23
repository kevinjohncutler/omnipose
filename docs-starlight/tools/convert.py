"""Convert the Omnipose Sphinx docs (RST + MyST notebooks) into a Starlight content tree.

  python convert.py <omnipose_docs_dir> <starlight_site_dir>

Reads only. Writes src/content/docs/**, public/_static, public/nb, src/styles/omnipose.css,
and report.json (unresolved links). Run after one `astro build` so dist/api/omnipose/symbols.json
exists for resolving :mod:/:func: references.
"""
import base64, json, os, re, shutil, subprocess, sys

DOCS, SITE = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SITE, "src/content/docs")
PUB = os.path.join(SITE, "public")

# page -> (source file, sidebar group); order mirrors the toctrees in index.rst
PAGES = [
    ("installation", "Basics"), ("inputs", "Basics"), ("settings", "Basics"), ("outputs", "Basics"),
    ("training", "Basics"), ("models", "Basics"),
    ("notebook", "Examples"), ("examples/mono_channel_bact", "Examples"),
    ("examples/multi_channel_cyto", "Examples"), ("examples/mono_channel_3D", "Examples"),
    ("command", "Examples"),
    ("cli", "Project"),
    ("affinity", "More"), ("contours", "More"), ("ncolor", "More"), ("diameter", "More"),
    ("gamma", "More"), ("logo", "More"),
]
MOVED = {"timelapses": "training", "train_via_notebook": "notebook"}  # pages that left the site -> where to send readers
ADMON = {"note": "note", "tip": "tip", "warning": "caution", "important": "caution", "danger": "danger",
         "seealso": "note", "hint": "tip", "attention": "caution", "caution": "caution", "error": "danger"}


def aside(kind):
    """Starlight aside opener titled like the Sphinx admonition (Furo shows "Warning", "Important", ...)."""
    t = {"seealso": "See also"}.get(kind, kind.capitalize())
    return f":::{ADMON.get(kind, 'note')}[{t}]"

report = {"unresolved": [], "titles": {}, "sphinx_broken": []}


def slug(s):
    """github-slugger, which Astro uses for heading ids."""
    s = s.lower().strip()
    s = re.sub(r"[^\w\- ]", "", s, flags=re.UNICODE)
    return s.replace(" ", "-")


def url(page, anchor=""):
    base = "/" + page.lower() + "/" if page else "/"
    return base + (f"#{anchor}" if anchor else "")


# ---------- API symbol index (from the pydocs build) ----------
SYM = {}
sp = os.path.join(SITE, "dist/api/omnipose/symbols.json")
if os.path.exists(sp):
    for s in json.load(open(sp))["symbols"]:
        SYM[s["path"]] = "/" + s["page"] + "/" + (f"#{s['anchor']}" if s["anchor"] else "")


def api_url(path):
    path = path.strip().removesuffix("()")
    if path in SYM:
        return SYM[path]
    # flattened paths (omnipose.core.masks_to_flows) -> the module that defines it
    head, _, name = path.rpartition(".")
    cands = [p for p in SYM if p.startswith(head + ".") and p.endswith("." + name)]
    if len(cands) == 1:
        return SYM[cands[0]]
    if "." not in path:  # bare name: Sphinx resolves it from the current module context
        cands = [p for p in SYM if p.endswith("." + path)]
        if len(cands) == 1:
            return SYM[cands[0]]
    report["unresolved"].append(("api", path))
    return None


# ---------- pass 1: titles and section labels for :doc: / :ref: ----------
LABELS = {}  # label -> (page, anchor)
SPHINX_IDS = {}  # page -> {docutils id: starlight slug}
LABEL_TEXT = {}  # label -> heading text (Sphinx uses it as the link text of a bare :ref:)


def sphinx_id(t):
    """docutils.nodes.make_id: what Sphinx uses for section ids (drops leading digits)."""
    t = re.sub(r"[^a-z0-9]+", "-", t.lower())
    return re.sub(r"^[^a-z]+", "", t).strip("-")
TITLES = {}  # page -> (title, sinebow)

TITLE_RST = re.compile(r"^:(sinebow\d+|header-2|header-3):`([^`]+)`\s*\n(={3,})\s*$", re.M)
TITLE_MD = re.compile(r"^\{(sinebow\d+|header-2|header-3)\}`([^`]+)`\s*\n(={3,})\s*$", re.M)
PLAIN_TITLE_MD = re.compile(r"\A\s*#[ \t]+([^\n]+?)[ \t]*$", re.M)  # "# Title" opening a notebook, no color role
# A saved imshow figure links its full-size tiles to the tile server of the kernel that drew it, which is gone.
DEAD_TILES = re.compile(r"""\s[\w-]+=(["'])https?://(?:127\.0\.0\.1|localhost):\d+/attach/[^"']*\1""")
EMPTY_FIGURE = re.compile(r"\s*<Figure size \S+ with 0 Axes>\s*")
KERNEL_WARNING = re.compile(r"/ipykernel_\d+/\S+: \w*Warning")


def color_of(role):
    m = re.match(r"sinebow(\d+)", role)
    return int(m.group(1)) if m else None


def nb_cells(page):
    return json.load(open(os.path.join(DOCS, page + ".ipynb")))["cells"]


def scan(page):
    if os.path.exists(os.path.join(DOCS, page + ".rst")):
        txt = open(os.path.join(DOCS, page + ".rst")).read()
        m = TITLE_RST.search(txt)
        hd = re.findall(r"^(?::header-[23]:`)?([^\n`]+?)`?\s*\n[-~^=]{3,}\s*$", txt, re.M)
        for lab in re.findall(r"^\.\. _([\w-]+):\s*\n\s*\n?([^\n]+)\n[-=~^]{3,}", txt, re.M):
            head = re.sub(r":[\w-]+:`([^`]+)`", r"\1", lab[1]).strip()
            LABELS[lab[0]] = (page, slug(head))
            LABEL_TEXT[lab[0]] = head
    else:
        txt = "\n".join("".join(c["source"]) for c in nb_cells(page) if c["cell_type"] == "markdown")
        m = TITLE_MD.search(txt)
        hd = re.findall(r"^(?:\{header-[23]\}`)?([^\n`{}]+?)`?\s*\n[-~^=]{3,}\s*$", txt, re.M)
        for lab, head in re.findall(r"^\(([\w-]+)\)=\s*\n+(?:#+ )?(?:\{[\w-]+\}`)?([^\n`]+)", txt, re.M):
            LABELS[lab] = (page, "" if head.strip() == (TITLE_MD.search(txt).group(2) if TITLE_MD.search(txt) else None) else slug(head.strip()))
        plain = PLAIN_TITLE_MD.search(txt)
        if not m and plain:
            TITLES[page] = (plain.group(1), None)
    title, col = (m.group(2), color_of(m.group(1))) if m else TITLES.get(page, (page.split("/")[-1], None))
    TITLES[page] = (title, col)
    SPHINX_IDS[page] = {sphinx_id(h.strip()): slug(h.strip()) for h in hd}
    SPHINX_IDS[page][sphinx_id(title)] = ""
    for h in hd:
        LABELS[f"{page}:{h.strip()}"] = (page, slug(h.strip()))


for p, _ in PAGES:
    scan(p)
LABELS["project-structure"] = ("", "project-structure")
report["titles"] = TITLES


def resolve_doc(target, here):
    t = target.strip()
    if t.endswith(".ipynb"):
        t = t[:-6]
    if not t.startswith("/") and "/" in here:
        cand = os.path.normpath(os.path.join(os.path.dirname(here), t))
        if cand in TITLES:
            t = cand
    t = t.lstrip("/")
    if t.startswith("../") and t[3:] in TITLES:
        report["sphinx_broken"].append((here, target))
        t = t[3:]
    if t in ("api/index", "api"):
        return "/api/omnipose/", "API reference"
    if t not in TITLES:
        report["unresolved"].append(("doc", here, target))
        return None, t
    return url(t), TITLES[t][0]


def resolve_ref(label, here):
    for key in (label, f"{here}:{label}"):
        if key in LABELS:
            p, a = LABELS[key]
            return url(p, a)
    report["unresolved"].append(("ref", here, label))
    return None


# ---------- link/role rewriting shared by RST (pre-pandoc) and MyST ----------
def link_md(text, href, code=False):
    t = f"`{text}`" if code else text
    return f"[{t}]({href})" if href else t


def rewrite_roles_md(s, here):
    """MyST {role}`...` -> Markdown."""
    def doc(m):
        txt, tgt = m.group(1), m.group(2)
        mm = re.match(r"(.*?)\s*<([^>]+)>$", txt)
        label, target = (mm.group(1), mm.group(2)) if mm else (None, txt)
        href, title = resolve_doc(target, here)
        return link_md(label or title, href)

    def ref(m):
        txt = m.group(2)
        mm = re.match(r"(.*?)\s*<([^>]+)>$", txt)
        label, target = (mm.group(1), mm.group(2)) if mm else (txt.split(":")[-1], txt)
        return link_md(label, resolve_ref(target, here))

    def api(m):
        txt = m.group(2).lstrip("~")
        mm = re.match(r"(.*?)\s*<([^>]+)>$", txt)
        label, target = (mm.group(1), mm.group(2)) if mm else (txt, txt)
        return link_md(label, api_url(target), code=True)

    s = re.sub(r"\{doc\}`([^`]+)`()", doc, s)
    s = re.sub(r"\{(ref)\}`([^`]+)`", ref, s)
    s = re.sub(r"\{(mod|func|class|meth|attr|obj|data)\}`([^`]+)`", api, s)
    s = re.sub(r"\{(py|bash|code)\}`([^`]+)`", r"`\2`", s)
    s = re.sub(r"\{(sinebow\d+)\}`([^`]+)`", r'<span class="\1">\2</span>', s)
    s = re.sub(r"\{header-[23]\}`([^`]+)`", r"\1", s)
    s = re.sub(r"\{math\}`([^`]+)`", r"$\1$", s)
    return s


def html_links(s):
    # raw links to Sphinx .html pages (`settings <settings.html>`__ etc.)
    def f(m):
        t = m.group(1).split("#")
        p = t[0][:-5]
        a = t[1] if len(t) > 1 else ""
        if p in TITLES:
            if a and a not in SPHINX_IDS[p]:
                report["sphinx_broken"].append((p, "#" + a))  # anchor missing on the live site too
                a = ""
            return f"({url(p, SPHINX_IDS[p].get(a, a) if a else '')})"
        report["unresolved"].append(("html", m.group(1)))
        return m.group(0)
    return re.sub(r"\((?!https?:)([\w/.-]+\.html(?:#[\w-]+)?)\)", f, s)


def admonitions_md(s):
    """pandoc gfm emits <div class="note"> ... </div>; turn into Starlight :::note asides."""
    out, stack = [], []
    for line in s.split("\n"):
        m = re.match(r'^<div class="(\w+)">\s*$', line)
        if m:
            kind = ADMON.get(m.group(1))
            stack.append(kind)
            out.append(aside(m.group(1)) if kind else line)
            continue
        if line.strip() == "</div>" and stack:
            kind = stack.pop()
            out.append(":::" if kind else line)
            continue
        if line.strip() == '<div class="title">':
            stack.append("title")
            continue
        out.append(line)
    s = "\n".join(out)
    # pandoc keeps the admonition title paragraph ("Note", "Tip") inside; drop it
    s = re.sub(r"(:::\w+\[[^\]]*\])\n\n?(?:Note|Tip|Warning|Important|Danger|See also|Hint|Attention|Caution|Error)\n", r"\1\n", s)
    return s


SHELL = re.compile(r"(?:\$ )?(?:(?:omnipose|python3?|pip3?|pipx|uvx?|conda|mamba|pixi|git|cd|export|set|source|mkdir|ls|sudo|apt|brew|curl|wget)"
                   r"(?!\s*[=(.,])\b|--\w)")
PYTHON = re.compile(r"^\s*(?:import|from|def|class|for|with|print)\b|[\w\])]\s*=\s|\w\(", re.M)


def label_fences(md):
    """Name the language of fences that have none: shell commands, Python, or plain text."""
    def f(m):
        code = [ln.strip() for ln in m.group(2).split("\n") if ln.strip() and not ln.strip().startswith("#")]
        lang = "bash" if code and SHELL.match(code[0]) else "python" if PYTHON.search(m.group(2)) else "text"
        return f"{m.group(1)}```{lang}\n{m.group(2)}{m.group(1)}```"
    return re.sub(r"^([ \t]*)``` *(?:unlabeled)?[ \t]*\n(.*?)^\1```(?=[ \t]*$)|(?:^([ \t]*)```.*?^\3```[ \t]*$)",
                  lambda m: m.group(0) if m.group(2) is None else f(m), md, flags=re.M | re.S)


def frontmatter(page, extra=""):
    title, col = TITLES[page]
    fm = f"---\ntitle: {json.dumps(title)}\n"
    if col is not None:
        fm += f"sinebow: {col}\n"
    # the notebook page is an "Overview" entry inside its sidebar group; name it in the previous/next links
    side = {"models": "next", "examples/mono_channel_bact": "prev"}.get(page)
    if side:
        fm += f"{side}: {json.dumps(TITLES['notebook'][0])}\n"
    return fm + extra + "---\n\n"


# ---------- RST pages ----------
LINKS_RST = open(os.path.join(DOCS, "links.rst")).read()


def cli_markdown():
    """sphinx-argparse equivalent (:nodefault:): usage, then a section per argument group listing each flag.
    Needs omnipose importable (the parser is built at runtime); falls back to a note."""
    code = r"""
import sys, json, argparse
sys.path[:0] = sys.argv[1:]
from omnipose.cli import get_arg_parser
p = get_arg_parser(); p.prog = 'omnipose'
fmt = p._get_formatter()
groups = []
for g in p._action_groups:
    acts = [a for a in g._group_actions if not isinstance(a, argparse._HelpAction) and a.help != argparse.SUPPRESS]
    if acts:
        groups.append({'title': g.title, 'description': g.description,
                       'actions': [{'opts': a.option_strings or [a.dest], 'help': fmt._expand_help(a) if a.help else ''} for a in acts]})
print(json.dumps({'usage': (p.usage or p.format_usage()).replace('%(prog)s', 'omnipose').strip(), 'groups': groups}))
"""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.join(DOCS, "../src"), os.path.join(DOCS, "../../ocdkit/src")],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and r.stdout.strip():
            d = json.loads(r.stdout.strip().splitlines()[-1])
            import html as _h

            def help_html(s):  # flags named in the help are code, so they do not wrap at their hyphens
                return re.sub(r"`([^`]+)`|(?<![\w-])(--[A-Za-z][\w-]*)", lambda m: f"<code>{m.group(1) or m.group(2)}</code>", _h.escape(s))
            usage = d["usage"] if d["usage"].startswith("usage:") else "usage: " + d["usage"]
            out = ["```text\n" + usage + "\n```\n"]
            for g in d["groups"]:
                out.append(f"## {g['title']}\n")
                if g["description"]:
                    out.append(g["description"] + "\n")
                items = "".join(f'<dt><code>{_h.escape(", ".join(a["opts"]))}</code></dt><dd>{help_html(a["help"])}</dd>'
                                for a in g["actions"])
                out.append(f'<dl class="cli-args">{items}</dl>\n')
            return "\n".join(out)
        err = (r.stderr.strip().splitlines() or ["no output"])[-1]
    except Exception as ex:  # noqa
        err = repr(ex)
    report["unresolved"].append(("cli", err))
    return f":::caution\nCLI reference not generated here: `{err}`. Build on a host with the Omnipose environment.\n:::\n"


def convert_rst(page):
    src = open(os.path.join(DOCS, page + ".rst")).read()
    src = re.sub(r"^\.\. include:: (\.\./)?sinebow\.rst\s*$", "", src, flags=re.M)
    src = re.sub(r"^\.\. include:: (\.\./)?links\.rst\s*$", LINKS_RST, src, flags=re.M)
    # .. include:: file  with optional :start-after: / :end-before: (docutils semantics)
    def include(m):
        path = os.path.normpath(os.path.join(DOCS, os.path.dirname(page), m.group(1).strip()))
        body = open(path).read()
        opts = dict(re.findall(r"^\s+:([\w-]+):\s*(.*?)\s*$", m.group(2) or "", re.M))
        if "start-after" in opts:
            body = body.split(opts["start-after"], 1)[1]
        if "end-before" in opts:
            body = body.split(opts["end-before"], 1)[0]
        return body
    src = re.sub(r"^\.\. include:: ([^\n]+)\n((?:[ \t]+:[\w-]+:.*\n)*)", include, src, flags=re.M)
    src = TITLE_RST.sub("", src, count=1)  # title goes to frontmatter
    # toctrees: Sphinx lists the entries in the page body unless :hidden:; the sidebar covers the rest
    def toctree(m):
        body = m.group(0)
        if re.search(r"^\s+:hidden:", body, re.M):
            return ""
        entries = [e.strip() for e in body.split("\n")[1:] if e.strip() and not e.strip().startswith(":")]
        return "".join(f"- :doc:`{e}`\n" for e in entries) + "\n"
    src = re.sub(r"^\.\. toctree::.*?(?=^\S|\Z)", toctree, src, flags=re.M | re.S)
    argparse_marker = "ARGPARSE_PLACEHOLDER_X"
    src = re.sub(r"^\.\. argparse::.*?(?=^\S|\Z)", argparse_marker + "\n\n", src, flags=re.M | re.S)
    # literal blocks (::) and bare code-block directives name no language; label_fences() works it out
    src = re.sub(r"^([ \t]*)\.\. code-block::[ \t]*$", r"\1.. code-block:: unlabeled", src, flags=re.M)
    src = re.sub(r"^([ \t]*)::[ \t]*$", r"\1.. code-block:: unlabeled", src, flags=re.M)
    src = re.sub(r"^([ \t]*)(?!\.\. )(\S[^\n]*?\S)::[ \t]*$", r"\1\2:\n\n\1.. code-block:: unlabeled", src, flags=re.M)
    # roles pandoc cannot know about -> plain RST it can
    src = re.sub(r":(?:py|bash):`([^`]+)`", r"``\1``", src)
    src = re.sub(r":header-[23]:`([^`]+)`", lambda m: re.sub(r"(^|\s)_", r"\1\\_", m.group(1)), src)
    src = re.sub(r":(sinebow\d+):`([^`]+)`", r"\2", src)

    def doc(m):
        txt = m.group(1)
        mm = re.match(r"(.*?)\s*<([^>]+)>$", txt, re.S)
        label, target = (mm.group(1), mm.group(2)) if mm else (None, txt)
        href, title = resolve_doc(target, page)
        label = re.sub(r"\s+", " ", label or title)
        return f"`{label} <{href}>`__" if href else label

    def ref(m):
        txt = m.group(1)
        mm = re.match(r"(.*?)\s*<([^>]+)>$", txt, re.S)
        label, target = (mm.group(1), mm.group(2)) if mm else (LABEL_TEXT.get(txt, txt.split(":")[-1]), txt)
        href = resolve_ref(target, page)
        return f"`{label} <{href}>`__" if href else label

    def api(m):
        txt = m.group(2).lstrip("~")
        href = api_url(txt)
        return f"`APICODE{txt}APICODE <{href}>`__" if href else f"``{txt}``"

    src = re.sub(r":doc:`([^`]+)`", doc, src)
    src = re.sub(r":ref:`([^`]+)`", ref, src)
    src = re.sub(r":(mod|func|class|meth|attr|obj|data):`([^`]+)`", api, src)
    md = subprocess.run(["pandoc", "-f", "rst", "-t", "gfm+tex_math_dollars", "--wrap=none", "--shift-heading-level-by=1",
                         "--lua-filter", os.path.join(HERE, "deflist.lua")],
                        input=src, capture_output=True, text=True, check=True).stdout
    md = re.sub(r"APICODE(.+?)APICODE", r"`\1`", md)
    md = re.sub(r"\$`([^`\n]+)`\$", r"$\1$", md)  # newer pandoc writes inline math as $`x`$
    md = re.sub(r'<span class="title-ref">(.+?)</span>', r"*\1*", md)  # RST default role: Furo shows italics
    md = label_fences(md)
    # GitHub alert blockquotes (> [!TIP]) -> Starlight asides
    def alert(m):
        body = re.sub(r"^> ?", "", m.group(2), flags=re.M).strip()
        return f"{aside(m.group(1).lower())}\n{body}\n:::\n"
    md = re.sub(r"^> \[!(\w+)\]\s*\n((?:^>.*\n?)+)", alert, md, flags=re.M)
    md = admonitions_md(md)
    md = html_links(md)
    md = md.replace("](_static/", "](/_static/").replace('src="_static/', 'src="/_static/')
    if argparse_marker in md:
        md = md.replace(argparse_marker, cli_markdown())
    return frontmatter(page) + md


# ---------- notebooks ----------
def nb_summary(what):
    return (f'<summary><span class="nb-collapsed">Show code cell {what}</span>'
            f'<span class="nb-expanded">Hide code cell {what}</span></summary>')


# one saved log line (rich writes each as its own <pre>, padded with spaces to the width of the terminal)
LOG_PRE = re.compile(r"""\s*(<pre style="white-space:pre;overflow-x:auto[^>]*>)(.*?)</pre>\s*""", re.S)
LONG_LOG = 8  # lines; longer logs start collapsed


def log_block(lines, collapse=True):
    """The log lines a cell printed in a row, as one block."""
    block = '<div class="nb-html nb-log">\n<pre>' + "\n".join(lines) + "</pre>\n</div>"
    if not collapse or len(lines) <= LONG_LOG:
        return block
    return (f'<details class="nb-hide">\n<summary><span class="nb-collapsed">Show log ({len(lines)} lines)</span>'
            f'<span class="nb-expanded">Hide log</span></summary>\n\n{block}\n\n</details>')


def figure_grids(parts):
    """Three or more interactive figures in a row (one small image each) share a grid."""
    out, run = [], []
    for p in parts + [""]:
        if p.startswith('<div class="nb-html">') and p.count('class="ocd-svgfig"') == 1:
            run.append(p)
            continue
        out += ['<div class="nb-grid">\n\n' + "\n\n".join(run) + "\n\n</div>"] if len(run) > 2 else run
        run = []
        out.append(p)
    return out[:-1]


def convert_nb(page):
    cells = nb_cells(page)
    slugdir = page.replace("/", "_")
    imgdir = os.path.join(PUB, "nb", slugdir)
    os.makedirs(imgdir, exist_ok=True)
    parts, n, titled = [], 0, False
    for c in cells:
        s = "".join(c["source"])
        tags = set(c.get("metadata", {}).get("tags", []))
        if "remove-cell" in tags:
            continue
        if c["cell_type"] == "markdown":
            s = re.sub(r"```\{eval-rst\}.*?```\s*", "", s, flags=re.S)
            s = re.sub(r"^\([\w-]+\)=\s*$", "", s, flags=re.M)
            if not titled and TITLE_MD.search(s):
                s = TITLE_MD.sub("", s, count=1)
                titled = True
            elif not titled and PLAIN_TITLE_MD.search(s):
                s = PLAIN_TITLE_MD.sub("", s, count=1)
                titled = True
            # setext headings written with roles -> ATX
            s = re.sub(r"^\{header-2\}`([^`]+)`\s*\n-{3,}\s*$", r"## \1", s, flags=re.M)
            s = re.sub(r"^\{header-3\}`([^`]+)`\s*\n[~^]{3,}\s*$", r"### \1", s, flags=re.M)
            s = re.sub(r"^\{header-2\}`([^`]+)`\s*$", r"## \1", s, flags=re.M)
            s = re.sub(r"^\{header-3\}`([^`]+)`\s*$", r"### \1", s, flags=re.M)
            s = re.sub(r"^```\{(\w+)\}\s*\n(.*?)^```", lambda m: f"{aside(m.group(1))}\n{m.group(2)}:::", s,
                       flags=re.M | re.S)
            s = rewrite_roles_md(s, page)
            s = html_links(s)
            parts.append(s.strip())
        elif c["cell_type"] == "code":
            if not s.strip():
                continue
            code = "```python showLineNumbers\n" + s.rstrip() + "\n```"
            if "remove-input" in tags:
                pass
            elif "hide-input" in tags:
                parts.append('<details class="nb-hide">\n' + nb_summary("source") + '\n\n<div class="nb-input">\n\n' + code + "\n\n</div>\n\n</details>")
            else:
                parts.append('<div class="nb-input">\n\n' + code + "\n\n</div>")
            if "remove-output" in tags:
                continue
            out_start, log = len(parts), []
            for o in c.get("outputs", []) + [{}]:  # the empty one writes out a log that ends the cell
                d = o.get("data", {})
                m = LOG_PRE.fullmatch("".join(d.get("text/html", "")))
                if m:
                    log += [ln.rstrip() for ln in m.group(2).split("\n") if ln.strip()]
                    continue
                if log and "application/vnd.jupyter.widget-view+json" not in d:  # progress bars are not shown
                    parts.append(log_block(log, "hide-output" not in tags))
                    log = []
                if o.get("output_type") == "stream":
                    t = "".join(o.get("text", "")).rstrip()
                    if t and not (o.get("name") == "stderr" and KERNEL_WARNING.search(t)):
                        parts.append('```text frame="none" class="nb-output"\n' + t + "\n```")
                elif "image/png" in d:
                    n += 1
                    fn = f"{n:02d}.png"
                    open(os.path.join(imgdir, fn), "wb").write(base64.b64decode(d["image/png"]))
                    parts.append(f'<img class="nb-img" src="/nb/{slugdir}/{fn}" alt="output {n}" />')
                elif "image/svg+xml" in d:
                    n += 1
                    fn = f"{n:02d}.svg"
                    open(os.path.join(imgdir, fn), "w").write("".join(d["image/svg+xml"]))
                    parts.append(f'<img class="nb-img" src="/nb/{slugdir}/{fn}" alt="output {n}" />')
                elif "text/html" in d and "application/vnd.jupyter.widget-view+json" not in d:
                    # Markdown ends a raw HTML block at the first blank line, which would print the rest of the
                    # output (e.g. the script of an imshow figure) as text; drop blank lines to keep one block.
                    html = re.sub(r"\n[ \t]*(?:\n[ \t]*)+", "\n", "".join(d["text/html"])).strip()
                    html = DEAD_TILES.sub("", html)
                    parts.append('<div class="nb-html">\n' + html + "\n</div>")
                elif EMPTY_FIGURE.fullmatch("".join(d.get("text/plain", ""))):
                    continue
                elif "text/plain" in d and "application/vnd.jupyter.widget-view+json" not in d:
                    parts.append('```text frame="none" class="nb-output"\n' + "".join(d["text/plain"]).rstrip() + "\n```")
            parts[out_start:] = figure_grids(parts[out_start:])
            if "hide-output" in tags and len(parts) > out_start:
                inner = "\n\n".join(parts[out_start:])
                del parts[out_start:]
                parts.append('<details class="nb-hide">\n' + nb_summary("output") + '\n\n' + inner + "\n\n</details>")
    return frontmatter(page) + "\n\n".join(p for p in parts if p) + "\n"


# ---------- write ----------
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
shutil.rmtree(os.path.join(PUB, "nb"), ignore_errors=True)
for p, _ in PAGES:
    is_rst = os.path.exists(os.path.join(DOCS, p + ".rst"))
    body = convert_rst(p) if is_rst else convert_nb(p)
    if not re.search(r"^#{2,3} ", re.sub(r"^```.*?^```", "", body, flags=re.M | re.S), re.M):
        body = body.replace("---\n\n", "tableOfContents: false\n---\n\n", 1)
    dst = os.path.join(OUT, p.lower() + ".md")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(body)

# index: README intro + the toctree cards
readme = open(os.path.join(DOCS, "../README.rst")).read()
intro = readme.split(".. _intro_start:")[1].split(".. _intro_stop:")[0]
intro_md = subprocess.run(["pandoc", "-f", "rst", "-t", "gfm+tex_math_dollars", "--wrap=none"], input=intro,
                          capture_output=True, text=True, check=True).stdout
intro_md = label_fences(intro_md).replace("](_static/", "](/_static/").replace('src="_static/', 'src="/_static/')
groups = {}
for p, g in PAGES:
    groups.setdefault(g, []).append(p)
groups["Project"].insert(0, "api")


def md_headings(page, levels):
    """(level, text, anchor) for the ## / ### headings of a converted page, as Astro will slug them."""
    out, inside = [], False
    body = re.sub(r"<!--.*?-->", "", open(os.path.join(OUT, page.lower() + ".md")).read(), flags=re.S)
    for line in body.split("\n"):
        if line.startswith("```"):
            inside = not inside
        m = None if inside else re.match(r"^(#{2,3}) (.+?)\s*$", line)
        if m and len(m.group(1)) in levels:
            text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", m.group(2)).replace("`", "").replace("*", "")
            text = re.sub(r"\\([_*])", r"\1", re.sub(r"<[^>]+>", "", text)).strip()
            out.append((len(m.group(1)), text, slug(text)))
    return out


def subtree(page, depth):
    """The toctree entries Sphinx showed under a page: maxdepth 3 lists ## and ###, maxdepth 2 only ##."""
    if page == "notebook":  # its children are the example notebooks, not its headings
        return "<ul>" + "".join(f'<li><a href="{url(c)}">{TITLES[c][0]}</a></li>'
                                for c in ("examples/mono_channel_bact", "examples/multi_channel_cyto", "examples/mono_channel_3D")) + "</ul>"
    hs = md_headings(page, (2, 3) if depth == 3 else (2,))
    if not hs:
        return ""
    html, open_l3 = "<ul>", False
    for i, (lvl, text, anchor) in enumerate(hs):
        if lvl == 2:
            if open_l3:
                html += "</ul></li>"; open_l3 = False
            nxt = hs[i + 1][0] if i + 1 < len(hs) else 2
            item = f'<a href="{url(page, anchor)}">{text}</a>'
            if nxt == 3:
                html += f"<li>{item}<ul>"; open_l3 = True
            else:
                html += f"<li>{item}</li>"
        else:
            html += f'<li><a href="{url(page, anchor)}">{text}</a></li>'
    if open_l3:
        html += "</ul></li>"
    return html + "</ul>"


api_modules = sorted({p for p in SYM if p.count(".") == 1})
DEPTH = {"Basics": 3, "Examples": 2, "Project": 2, "More": 2}  # maxdepth of each toctree in index.rst


def card(g):
    items = []
    for p in groups[g]:
        if p in ("examples/mono_channel_bact", "examples/multi_channel_cyto", "examples/mono_channel_3D"):
            continue  # listed under "In a notebook"
        if p == "api":
            items.append('<li><a href="/api/omnipose/">API</a></li>')
        else:
            items.append(f'<li><a href="{url(p)}">{TITLES[p][0]}</a>{subtree(p, DEPTH[g])}</li>')
    return f'<div class="toc-card"><p class="toc-card-title">{g}</p><ul>{"".join(items)}</ul></div>'


# index.rst between the README intro and the card grid (the "Project structure" section), read from the source
_idx = open(os.path.join(DOCS, "index.rst")).read()
_body = _idx.split(":end-before: .. _intro_stop:", 1)[1].split(".. grid::", 1)[0]
_body = re.sub(r"^\.\. _[\w-]+:\s*$", "", _body, flags=re.M)
_body = re.sub(r"^\|\s*$", "", _body, flags=re.M)
_body = re.sub(r":doc:`api/index`", "`API reference </api/omnipose/>`__", _body)
_body = re.sub(r":doc:`([^`]+)`", lambda m: (lambda h, t: f"`{t} <{h}>`__" if h else t)(*resolve_doc(m.group(1), "index")), _body)
index_body = subprocess.run(["pandoc", "-f", "rst", "-t", "gfm", "--wrap=none", "--shift-heading-level-by=1"],
                            input=_body + "\n\n" + LINKS_RST, capture_output=True, text=True, check=True).stdout.strip()
index_body = label_fences(index_body)

# sphinx-design grid 1 1 2 2: Basics alone on the left, Examples / Project / More stacked on the right
cards = [f'<div class="toc-col">{card("Basics")}</div>',
         f'<div class="toc-col">{card("Examples")}{card("Project")}{card("More")}</div>']
index = ('---\ntitle: "Omnipose"\nsinebow: 10\ntableOfContents: false\nhideTitle: true\nnext: {link: /installation/, label: Installation}\n---\n\n'
         '<img class="home-graphic no-lightbox" src="/_static/logo3.png" alt="Omnipose segmentation of bacteria" />\n\n' + intro_md +
         "\n" + index_body + "\n\n"
         '<div class="toc-grid">\n' + "\n".join(cards) + "\n</div>\n")
open(os.path.join(OUT, "index.md"), "w").write(index)

# static images referenced by pages (skip tif/npz payloads)
sd = os.path.join(PUB, "_static")
os.makedirs(sd, exist_ok=True)
for f in os.listdir(os.path.join(DOCS, "_static")):
    if f.lower().endswith((".png", ".gif", ".svg", ".ico", ".jpg", ".jpeg")) and f != "logo3.png":
        shutil.copyfile(os.path.join(DOCS, "_static", f), os.path.join(sd, f))

# old Sphinx URLs -> new pages (static meta-refresh stubs work on any host)
for p, to in [(p, p) for p, _ in PAGES] + list(MOVED.items()):
    stub = os.path.join(PUB, p + ".html")
    os.makedirs(os.path.dirname(stub), exist_ok=True)
    open(stub, "w").write(f'<!doctype html><meta charset="utf-8"><title>Redirecting</title>'
                          f'<link rel="canonical" href="{url(to)}"><meta http-equiv="refresh" content="0; url={url(to)}">'
                          f'<a href="{url(to)}">{TITLES[to][0]}</a>\n')

# sidebar per-page colors + sidebar config
css = []
for p, (t, col) in TITLES.items():
    if col is not None:
        css.append(f'.sidebar-content a[href="{url(p)}"], .toc-card a[href="{url(p)}"] {{ color: var(--sinebow{col}) !important; }}')
    css.append('.sidebar-content details:has(> ul > li > a[href="/notebook/"]) a[href="/notebook/"] { color: inherit !important; }')
css.append('.sidebar-content details > ul > li:has(> a[href="/notebook/"]) { display: none; }')
css.append('.sidebar-content a.omni-group-link { color: inherit; text-decoration: none; padding: 0; }')
css.append('.sidebar-content a.omni-group-link[aria-current="page"] { font-weight: 700; color: var(--sl-color-white) !important; }')
css.append('.toc-card a[href^="/api/omnipose/"] { color: var(--sinebow20) !important; }')
open(os.path.join(SITE, "src/styles/sidebar-colors.css"), "w").write("\n".join(css) + "\n")
sidebar = []
for g in ("Basics", "Examples", "Project", "More"):
    sidebar.append({"label": g, "items": [p.lower() for p in groups[g] if p != "api"]})
json.dump(sidebar, open(os.path.join(SITE, "sidebar.json"), "w"), indent=1)
json.dump(report, open(os.path.join(SITE, "report.json"), "w"), indent=1)
print(f"{len(PAGES)} pages, unresolved: {len(report['unresolved'])}, broken in Sphinx too: {report['sphinx_broken']}")
for u in report["unresolved"]:
    print("  ", u)
