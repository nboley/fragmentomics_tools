"""Adapted from docs_update/verify/check_api_doc.py: check the PATCHED
API_DOCUMENTATION.md against the real HEAD code (b3ece21 export)."""
import re
from fragmentomics_tools import dataframe as d, region as r, fldist, geometry, intervals, annotation
from fragmentomics_tools.fragment_array import fragment_array as fa

P = "/tmp/patched/API_DOCUMENTATION.md"
CLASSES = {
    "Region": r.Region, "DataFrameBase": d.DataFrameBase,
    "RegionDataFrame": d.RegionDataFrame,
    "SampleAndRegionDataFrame": d.SampleAndRegionDataFrame,
    "SampleDataFrame": d.SampleDataFrame, "FlDist": fldist.FlDist,
    "FragmentArray": fa.FragmentArray, "RegionFragmentArray": fa.RegionFragmentArray,
    "PositionalAnnotation": annotation.PositionalAnnotation,
    "AnnotationCannotFollowError": annotation.AnnotationCannotFollowError,
}
MODULES = {"intervals.py": intervals, "geometry.py": geometry}
text = open(P).read()
heads = list(re.finditer(r"^(#{3,4}) `?([A-Za-z_.]+)`?\s*$", text, re.M))
bad = 0
for k, m in enumerate(heads):
    name = m.group(2)
    end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
    body = text[m.end():end]
    listed = set(re.findall(r"^- `([A-Za-z_]+)\(", body, re.M))
    if name in CLASSES:
        c = CLASSES[name]
        own = {n for n, v in vars(c).items() if callable(v) or isinstance(v, (property, classmethod, staticmethod))}
        missing = sorted(x for x in listed if not hasattr(c, x))
        omitted = sorted(own - listed)
        print(f"{name}: listed={len(listed)} not-on-class={missing} own-but-unlisted={omitted}")
        bad += len(missing)
    elif name in MODULES:
        mod = MODULES[name]
        missing = sorted(x for x in listed if not hasattr(mod, x))
        print(f"{name}: listed={len(listed)} missing={missing}")
        bad += len(missing)
print("BAD", bad)
