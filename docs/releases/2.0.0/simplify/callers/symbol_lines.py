"""Code/prose lines inside each named def/class-attr in the proto tree (loc.py rules)."""
import ast, pathlib, sys
R = pathlib.Path(sys.argv[1]) / "fragmentomics_tools"
want = [l.split() for l in open(sys.argv[2]) if l.strip() and not l.startswith("#")]
cache = {}
def load(f):
    if f not in cache:
        src = (R / f).read_text(); lines = src.splitlines(); tree = ast.parse(src)
        doc = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                b = n.body
                if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) and isinstance(b[0].value.value, str):
                    doc.update(range(b[0].lineno, b[0].end_lineno + 1))
        cache[f] = (lines, tree, doc)
    return cache[f]
def find(tree, path):
    nodes = tree.body
    for part in path:
        hit = None
        for n in nodes:
            names = []
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)): names = [n.name]
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                names = [t.id for t in tg if isinstance(t, ast.Name)]
            if part in names: hit = n; break
        if hit is None: return None
        nodes = getattr(hit, "body", [])
    return hit
tc = tp = 0
for f, sym in want:
    lines, tree, doc = load(f)
    n = find(tree, sym.split("."))
    if n is None: print(f"{f:20s} {sym:45s} NOT FOUND"); continue
    start = min([d.lineno for d in getattr(n, "decorator_list", [])] + [n.lineno])
    c = p = 0
    for i in range(start, n.end_lineno + 1):
        s = lines[i - 1].strip()
        if not s: continue
        if i in doc or s.startswith("#"): p += 1
        else: c += 1
    tc += c; tp += p
    print(f"{f.split('/')[-1]:20s} {sym:45s} code={c:3d} prose={p:3d}")
print("TOTAL", tc, tp)
