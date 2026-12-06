import json, collections

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))
by = collections.defaultdict(lambda: collections.Counter())
for h in hits:
    if h["archived"]:
        continue
    kind = "notebook" if h["file"].endswith(".ipynb") else "py"
    by[h["api"]][kind] += 1
    by[h["api"]]["files_" + kind] = by[h["api"]].get("files_" + kind, set())

# distinct file counts
by_files = collections.defaultdict(lambda: {"py": set(), "notebook": set()})
for h in hits:
    if h["archived"]:
        continue
    kind = "notebook" if h["file"].endswith(".ipynb") else "py"
    by_files[h["api"]][kind].add(h["file"])

for api in sorted(by.keys()):
    c = by[api]
    f = by_files[api]
    print(f"{api}: py_lines={c.get('py',0)} py_files={len(f['py'])} nb_lines={c.get('notebook',0)} nb_files={len(f['notebook'])}")
