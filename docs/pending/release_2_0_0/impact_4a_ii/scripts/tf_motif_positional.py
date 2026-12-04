import json, re

hits = json.load(open("/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/raw_hits.json"))
for h in hits:
    if h["archived"] or h["api"] != "center_regions_on_tf_motif_any":
        continue
    print(h["file"], "|", h["loc"], "|", h["snippet"])
