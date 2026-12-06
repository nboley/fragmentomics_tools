"""Count live callers of candidate symbols.

FT repo: tracked files at REV (git grep / git show; .claude/worktrees never searched).
BP repo: tracked files of biomarker-projects HEAD (git ls-files), same rule.
Notebooks: code-cell SOURCE only (outputs ignored).
Hits inside the symbol's own defining line(s) are excluded by skipping lines
matching `def NAME` / `NAME =` / `class NAME`.
Usage: python count_callers.py REV symbols.tsv  (tsv: label<TAB>regex)
"""
import json, re, subprocess, sys, collections
FT = "/home/nathanboley/src/fragmentomics_tools"
BP = "/home/nathanboley/src/biomarker-projects"
rev, spec = sys.argv[1], sys.argv[2]

def run(args, cwd):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True).stdout

def ft_files():
    return run(["git", "ls-tree", "-r", "--name-only", rev], FT).split()

def ft_read(p):
    return run(["git", "show", f"{rev}:{p}"], FT)

def bp_files():
    return run(["git", "ls-files"], BP).split("\n")

def bp_read(p):
    try:
        return open(f"{BP}/{p}", encoding="utf-8", errors="replace").read()
    except (FileNotFoundError, IsADirectoryError):
        return ""

def nb_source(text):
    try:
        nb = json.loads(text)
    except Exception:
        return ""
    out = []
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            s = c.get("source", "")
            out.append("".join(s) if isinstance(s, list) else s)
    return "\n".join(out)

def bucket_ft(p):
    if p.startswith("fragmentomics_tools/"):
        return "ft_lib"
    if p.startswith(("test/", "tests/")) or "/test" in p:
        return "ft_tests"
    return "ft_other"

corpus = []  # (bucket, path, text)
for p in ft_files():
    if p.endswith(".py"):
        corpus.append((bucket_ft(p), p, ft_read(p)))
    elif p.endswith(".ipynb"):
        corpus.append(("ft_nb", p, nb_source(ft_read(p))))
for p in bp_files():
    if p.endswith(".py"):
        corpus.append(("bp_py", p, bp_read(p)))
    elif p.endswith(".ipynb"):
        corpus.append(("bp_nb", p, nb_source(bp_read(p))))

for line in open(spec):
    if not line.strip() or line.startswith("#"):
        continue
    label, rx = line.rstrip("\n").split("\t")
    name = label.split(".")[-1]
    rgx = re.compile(rx)
    defn = re.compile(rf"^\s*(def|class)\s+{re.escape(name)}\b|^\s*{re.escape(name)}\s*[:=]")
    counts = collections.Counter(); files = collections.defaultdict(set)
    for b, p, text in corpus:
        for ln in text.splitlines():
            if rgx.search(ln) and not defn.search(ln):
                counts[b] += 1; files[b].add(p)
    cols = ["ft_lib", "ft_tests", "ft_other", "ft_nb", "bp_py", "bp_nb"]
    print(label + "\t" + "\t".join(f"{counts[c]}({len(files[c])})" for c in cols))
    if "-v" in sys.argv:
        for c in cols:
            for f in sorted(files[c]):
                print(f"    {c}: {f}")
