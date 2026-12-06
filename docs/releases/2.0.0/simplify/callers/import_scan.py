"""Which names do callers import from the 7 library modules? AST over .py; regex over notebook code cells.
FT: tracked files at REV. BP: tracked files at HEAD. Prints module, name, count, sample files."""
import ast, json, re, subprocess, sys, collections
FT = "/home/nathanboley/src/fragmentomics_tools"; BP = "/home/nathanboley/src/biomarker-projects"
rev = sys.argv[1]
MODS = {"fragmentomics_tools.dataframe", "fragmentomics_tools.region", "fragmentomics_tools.geometry",
        "fragmentomics_tools.intervals", "fragmentomics_tools.annotation", "fragmentomics_tools.fldist",
        "fragmentomics_tools.fragment_array.fragment_array", "fragmentomics_tools.fragment_array"}
def sh(a, cwd): return subprocess.run(a, cwd=cwd, capture_output=True, text=True).stdout
src = []
for p in sh(["git", "ls-tree", "-r", "--name-only", rev], FT).split():
    if p.endswith((".py", ".ipynb")): src.append(("ft", p, sh(["git", "show", f"{rev}:{p}"], FT)))
for p in sh(["git", "ls-files"], BP).split("\n"):
    if p.endswith((".py", ".ipynb")):
        try: src.append(("bp", p, open(f"{BP}/{p}", encoding="utf-8", errors="replace").read()))
        except Exception: pass
hits = collections.defaultdict(lambda: collections.defaultdict(set))
for repo, p, t in src:
    chunks = []
    if p.endswith(".ipynb"):
        try: nb = json.loads(t)
        except Exception: continue
        for c in nb.get("cells", []):
            if c.get("cell_type") == "code":
                s = c["source"]; s = "".join(s) if isinstance(s, list) else s
                chunks.append("\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!"))))
    else:
        chunks = [t]
    for ch in chunks:
        try: tree = ast.parse(ch)
        except Exception: continue
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module in MODS:
                for a in n.names:
                    kind = "nb" if p.endswith(".ipynb") else "py"
                    hits[(n.module, a.name)][f"{repo}_{kind}"].add(p)
for (m, name), d in sorted(hits.items()):
    print(f"{m.split('.')[-1]:15s} {name:40s} " + " ".join(f"{k}={len(v)}" for k, v in sorted(d.items())))
