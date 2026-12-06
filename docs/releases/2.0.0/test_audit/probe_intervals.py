"""Audit probe: behaviours the in-scope tests do not exercise. Read-only."""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from fragmentomics_tools.dataframe import RegionDataFrame as R
from fragmentomics_tools import intervals as I


def r(d, ref="hg38"):
    return R(pd.DataFrame(d), ref=ref)


a = r({"contig": ["chr1"] * 4, "start": [100, 150, 400, 450],
       "stop": [200, 300, 500, 600], "strand": ["+", "-", ".", "."]})
print("merge same_strand:\n", I.merge(a, same_strand=True))
print("merge default:\n", I.merge(a))
print("cluster same_strand:", list(I.cluster(a, same_strand=True)))
b = r({"contig": ["chr1", "chr1"], "start": [120, 130], "stop": [140, 135],
       "strand": ["-", "."]})
print("nearest same_strand:\n", I.nearest(a, b, same_strand=True))
try:
    print(I.overlaps(a, pd.DataFrame({"contig": ["chr1"], "start": [0], "stop": [1000]})))
except Exception as e:
    print("plain b ->", type(e).__name__, e)
c = r({"contig": ["chr1"], "start": [100], "stop": [200], "strand": [None]})
print("None vs None same_strand:", list(I.overlaps(c, c, same_strand=True)))
e = R(pd.DataFrame(columns=["contig", "start", "stop"]), ref="hg38")
for f in ("overlaps", "overlap_indices", "nearest"):
    try:
        print(f, "empty a:", len(getattr(I, f)(e, a)))
    except Exception as ex:
        print(f, "empty a ->", type(ex).__name__, ex)
try:
    print("merge empty:", len(I.merge(e)))
except Exception as ex:
    print("merge empty ->", type(ex).__name__, ex)
try:
    print("pad -1:", list(I.overlaps(a, a, pad=-1)))
except Exception as ex:
    print("pad -1 ->", type(ex).__name__, ex)
# merge keeps ref
print("merge ref:", I.merge(r({"contig": ["chr1"], "start": [1], "stop": [2]}, ref="hg19")).ref)
# from_beds_merged single file overlapping rows (B11)
import os, tempfile
d = "/efs/analytics/nathanboley/em_evidence/version_2/test_audit"
p = os.path.join(d, "probe_one.bed")
with open(p, "w") as fh:
    fh.write("chr1\t100\t200\tx\t0\t-\nchr1\t150\t300\ty\t0\t+\n")
m = R.from_beds_merged([p], ref="hg38")
print("from_beds_merged single overlapping:", len(m), list(m.columns))
os.remove(p)
