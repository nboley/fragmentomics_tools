import json, re, sys

path = sys.argv[1]
lo, hi = int(sys.argv[2]), int(sys.argv[3])
nb = json.load(open(path, errors="replace"))
for ci, cell in enumerate(nb.get("cells", [])):
    if ci < lo or ci > hi:
        continue
    src_list = cell.get("source", [])
    src = "".join(src_list) if isinstance(src_list, list) else str(src_list)
    if re.search(r"\bsrdf\s*=", src):
        print(f"--- cell {ci} ---")
        print(src)
        print()
