import json

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))
for h in hits:
    if h["api"] != "expand_regions_any":
        continue
    if "expand_regions(0" in h["snippet"] or "expand_regions( 0" in h["snippet"]:
        print(h["archived"], h["file"], h["loc"], h["snippet"])
