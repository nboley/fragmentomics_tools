import json, os, re, sys

ROOT = "/home/nathanboley/src"
SKIP_DIR_NAMES = {".claude", ".git", "__pycache__", ".ipynb_checkpoints", "node_modules"}

# Unlike the pre-release scan, fragmentomics_tools itself (scripts/, the
# package) IS included -- the task asks for internal callers too. Only
# .claude/worktrees under any repo is skipped (worktree copies pollute
# results), matching the pre-release scan's convention otherwise.

PATTERNS = {
    # inplace= keyword, on every function the 4a-ii changelog says lost it.
    "inplace_kw": r"\.(resize_regions|expand_regions|truncate_regions|center_on_summit|center_regions_on_tf_motif|_resize_region_boundaries)\([^)]*\binplace\s*=",
    # bin_regions_into_windows never had `inplace` (confirmed by diff) but
    # still flagged for completeness per the task's explicit list.
    "bin_regions_into_windows_inplace_kw": r"\.bin_regions_into_windows\([^)]*\binplace\s*=",
    # any call to the seven methods, to manually check positional-arg counts
    # and SRDF/fragment-array context around each hit.
    "resize_regions_any": r"\.resize_regions\(",
    "expand_regions_any": r"\.expand_regions\(",
    "truncate_regions_any": r"\.truncate_regions\(",
    "bin_regions_into_windows_any": r"\.bin_regions_into_windows\(",
    "center_on_summit_any": r"\.center_on_summit\(",
    "center_regions_on_tf_motif_any": r"\.center_regions_on_tf_motif\(",
    "lift_over_any": r"\.lift_over\(",
    "attach_fragment_arrays_any": r"\.attach_fragment_arrays\(",
}

NOISE_LINE_RE = re.compile(r"""^\s*(All public|dir\(|print\(dir|\[.*'[a-z_]+',\s*'[a-z_]+'.*\]|'[a-z_]+',\s*'[a-z_]+')""")

ARCHIVE_TS_RE = re.compile(r"__\d{8}_\d{6}")


def is_archived(path):
    low = path.lower()
    base = os.path.basename(low)
    if "archive/" in low or "duplicate_notebooks/" in low or "/attic/" in low:
        return True
    if "/.notebook_backups/" in low or "/.ipynb_checkpoints/" in low:
        return True
    if "backup" in base or ".bak" in base:
        return True
    if ARCHIVE_TS_RE.search(base):
        return True
    return False


def scan_py(path):
    hits = []
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return hits
    for i, line in enumerate(lines, 1):
        for name, pat in PATTERNS.items():
            if re.search(pat, line):
                hits.append((name, i, line.strip()[:220]))
    return hits


def scan_ipynb(path):
    hits = []
    try:
        nb = json.load(open(path, errors="replace"))
    except Exception as e:
        return [("PARSE_ERROR", 0, str(e))]
    for ci, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src_list = cell.get("source", [])
        src = "".join(src_list) if isinstance(src_list, list) else str(src_list)
        for i, line in enumerate(src.splitlines(), 1):
            if NOISE_LINE_RE.search(line):
                continue
            for name, pat in PATTERNS.items():
                if re.search(pat, line):
                    hits.append((name, f"cell{ci}:L{i}", line.strip()[:220]))
    return hits


def main():
    all_hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        parts = dirpath.split(os.sep)
        if ".claude" in parts or "worktrees" in parts:
            continue
        for fn in filenames:
            path = os.path.join(dirpath, fn)
            if fn.endswith(".py"):
                hits = scan_py(path)
            elif fn.endswith(".ipynb"):
                hits = scan_ipynb(path)
            else:
                continue
            for name, loc, snippet in hits:
                all_hits.append({"api": name, "file": path, "loc": loc, "snippet": snippet,
                                  "archived": is_archived(path)})
    print(json.dumps(all_hits))


if __name__ == "__main__":
    main()
