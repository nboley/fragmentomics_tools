import json, collections

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))
by_api = collections.defaultdict(lambda: {"live": 0, "archived": 0})
for h in hits:
    by_api[h["api"]]["archived" if h["archived"] else "live"] += 1
for k, v in sorted(by_api.items()):
    print(k, v)
print("TOTAL", len(hits))
