"""Griffe extension for the API pages: shows docstring prose as prose and leaves out undocumented internals.

Loaded by starlight-pydocs (see site/astro.config.mjs) after griffe has parsed the package.
"""
import re

import griffe

CODE_SPAN = re.compile(r"(`+)(?:.|\n)+?\1")
# --flag, 'auto', "0,1": literal values ("a" | "b" too; other "words" may be plain prose). In plain text the site would turn them into dashes and curly quotes.
LITERAL = re.compile(r"""(?<![\w`'"\[-])(?:--[A-Za-z][\w-]*|'[\w.+/-]+'|"[\d,]+"|"\w+"(?= \||[^"\n]{0,9} \| ")|(?<=\| )"\w+")(?![\w`'"])""")
HTML_LIKE = re.compile(r"(?<!\\)<(?=[A-Za-z/])(?!https?:)")  # <n pixels> would vanish as an HTML tag
LOGGER = re.compile(r"\bget_?[lL]ogger\(")


def outside_code(fn, text):
    """Apply fn to the parts of a Markdown string that are not code spans."""
    out, pos = [], 0
    for m in CODE_SPAN.finditer(text):
        out += [fn(text[pos:m.start()]), m.group(0)]
        pos = m.end()
    return "".join(out) + fn(text[pos:])


def literals(text):
    def lines(part):  # indented lines are code blocks or continuation lines; leave them as written
        return "\n".join(ln if ln.startswith("    ") or ln.lstrip().startswith(">>>") else
                         LITERAL.sub(lambda m: f"`{m.group(0)}`", HTML_LIKE.sub(r"\<", ln)) for ln in part.split("\n"))
    return outside_code(lines, text)


def prose_returns(section):
    """An untyped Returns sentence is parsed as a type, one entry per line; make it a description again."""
    out = []
    for v in section.value:
        prose = isinstance(v.annotation, str) and v.annotation and not v.description
        if not prose:
            out.append(v)
            continue
        if not v.name and out and not out[-1].name and out[-1].annotation is None:
            out[-1].description += "\n" + v.annotation
        else:
            v.annotation, v.description = None, v.annotation
            out.append(v)
    section.value[:] = out


class OmniposeDocs(griffe.Extension):
    def on_package(self, *, pkg, **kwargs):
        self.visit(pkg)

    def visit(self, obj):
        if obj.docstring:
            self.clean(obj.docstring)
        for name, m in list(obj.members.items()):
            if m.is_alias:
                continue
            if m.is_attribute and not m.docstring and self.internal(m, obj):
                obj.del_member(name)
                continue
            self.visit(m)

    @staticmethod
    def internal(attr, parent):
        """Undocumented `self.x = ...` lines and module loggers."""
        if parent.is_class:
            return attr.labels == {"instance-attribute"} and "dataclass" not in parent.labels
        return bool(LOGGER.search(str(attr.value)))

    @staticmethod
    def clean(doc):
        for s in doc.parsed:
            if s.kind.value in ("returns", "yields"):
                prose_returns(s)
            if s.kind.value == "text":
                s.value = literals(s.value)
            elif isinstance(s.value, list):
                for v in s.value:
                    if isinstance(getattr(v, "description", None), str):
                        v.description = literals(v.description)
