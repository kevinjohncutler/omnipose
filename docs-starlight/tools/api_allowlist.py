"""Allow-list of objects DEFINED in the package (not imported), for starlight-pydocs."""
import ast, json, os, sys
src, out = sys.argv[1], sys.argv[2]
inc = []
root = os.path.join(src, "omnipose")
for d, dirs, files in os.walk(root):
    dirs[:] = sorted(x for x in dirs if not x.startswith(("_", ".")) and x != "__pycache__")
    for f in sorted(files):
        if not f.endswith(".py") or (f.startswith("_") and f != "__init__.py"):
            continue
        rel = os.path.relpath(os.path.join(d, f), src)[:-3].replace(os.sep, ".")
        mod = rel[:-9] if rel.endswith(".__init__") else rel
        inc.append(mod)  # the module page itself
        try:
            tree = ast.parse(open(os.path.join(d, f), encoding="utf-8").read())
        except SyntaxError:
            continue
        for n in tree.body:
            names = []
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [n.name]
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                names = [t.id for t in tg if isinstance(t, ast.Name)]
            for nm in names:
                if nm.startswith("_"):
                    continue
                inc.append(f"{mod}.{nm}")
                if isinstance(n, ast.ClassDef):
                    inc.append(f"{mod}.{nm}.*")
json.dump(inc, open(out, "w"))
print(len(inc), "patterns")
