import json, re, sys

GEOM_RE = re.compile(
    r"\.(resize_regions|expand_regions|truncate_regions|bin_regions_into_windows"
    r"|center_on_summit|center_regions_on_tf_motif|lift_over)\("
)
ATTACH_RE = re.compile(r"\.attach_fragment_arrays\(")

files = [l.strip() for l in open(sys.argv[1]) if l.strip().endswith(".ipynb")]

for path in files:
    try:
        nb = json.load(open(path, errors="replace"))
    except Exception as e:
        print(f"PARSE_ERROR {path}: {e}")
        continue
    seen_attach = False
    attach_loc = None
    flagged = []
    for ci, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src_list = cell.get("source", [])
        src = "".join(src_list) if isinstance(src_list, list) else str(src_list)
        for li, line in enumerate(src.splitlines(), 1):
            if ATTACH_RE.search(line) and not seen_attach:
                seen_attach = True
                attach_loc = f"cell{ci}:L{li}"
            m = GEOM_RE.search(line)
            if m and seen_attach:
                flagged.append((f"cell{ci}:L{li}", m.group(1), line.strip()[:200]))
    if flagged:
        print(f"### {path}  (attach at {attach_loc})")
        for loc, api, snippet in flagged:
            print(f"  {loc} [{api}]: {snippet}")
