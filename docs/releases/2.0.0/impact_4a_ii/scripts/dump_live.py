import json, sys

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))
api = sys.argv[1]
for h in hits:
    if h["api"] == api and not h["archived"]:
        print(f"{h['file']} | {h['loc']} | {h['snippet']}")
