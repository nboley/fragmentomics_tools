import json, re

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))

# For each of resize_regions/expand_regions/truncate_regions, look at the
# snippet text and flag any call whose parenthesized argument list (as much
# as is visible in the 220-char truncated snippet) contains a second
# positional (non-keyword) argument -- i.e. a comma not immediately
# followed eventually by `name=`.
PAT = {
    "resize_regions": re.compile(r"\.resize_regions\(([^)]*)\)"),
    "expand_regions": re.compile(r"\.expand_regions\(([^)]*)\)"),
    "truncate_regions": re.compile(r"\.truncate_regions\(([^)]*)\)"),
}

def positional_args(argstr):
    # crude top-level comma split (no nested parens expected in practice
    # for these call sites; good enough for a flag-for-review pass)
    depth = 0
    parts = []
    cur = ""
    for ch in argstr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    positional = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", p):
            continue  # keyword
        if p.startswith("*"):
            continue
        positional.append(p)
    return positional


seen = set()
for h in hits:
    if h["archived"]:
        continue
    api = h["api"].replace("_any", "")
    if api not in PAT:
        continue
    m = PAT[api].search(h["snippet"])
    if not m:
        continue
    pos = positional_args(m.group(1))
    if len(pos) >= 2:
        key = (h["file"], h["loc"])
        if key in seen:
            continue
        seen.add(key)
        print(f"{h['file']} | {h['loc']} | {api} | positional_args={pos} | {h['snippet']}")
