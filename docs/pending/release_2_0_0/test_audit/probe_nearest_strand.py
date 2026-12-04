"""Audit probe: nearest(same_strand=True) when the closest B is opposite-strand,
and interval ops on a zero-row slice. Read-only."""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from fragmentomics_tools.dataframe import RegionDataFrame as R
from fragmentomics_tools import intervals as I


def r(d, ref="hg38"):
    return R(pd.DataFrame(d), ref=ref)


a = r({"contig": ["chr1"], "start": [1000], "stop": [1100], "strand": ["+"]})
# B[0] is "-" and book-ended-close (gap 0 -> distance 1);
# B[1] is "+" and 100 bp away (gap 100 -> distance 101).
b = r({"contig": ["chr1", "chr1"], "start": [1100, 1200], "stop": [1150, 1300],
       "strand": ["-", "+"]})
print("nearest same_strand=True:\n", I.nearest(a, b, same_strand=True))
print("expected (bedtools closest -s -d): a_pos 0, b_pos 1, distance 101")

z = r({"contig": ["chr1", "chr1"], "start": [1, 10], "stop": [5, 20]}).iloc[[]]
print("zero-row slice dtypes:", dict(z.dtypes.astype(str)))
for f in ("overlaps", "overlap_indices", "nearest"):
    try:
        print(f, "zero-row a:", len(getattr(I, f)(z, b)))
    except Exception as ex:
        print(f, "zero-row a ->", type(ex).__name__, ex)
for f in ("merge", "cluster"):
    try:
        print(f, "zero-row:", len(getattr(I, f)(z)))
    except Exception as ex:
        print(f, "zero-row ->", type(ex).__name__, ex)
