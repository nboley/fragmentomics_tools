import json, sys

path = sys.argv[1]
cell_ids = [int(x) for x in sys.argv[2:]]
nb = json.load(open(path, errors="replace"))
for ci, cell in enumerate(nb.get("cells", [])):
    if ci in cell_ids:
        src_list = cell.get("source", [])
        src = "".join(src_list) if isinstance(src_list, list) else str(src_list)
        print(f"--- cell {ci} ({cell.get('cell_type')}) ---")
        print(src)
        print()
