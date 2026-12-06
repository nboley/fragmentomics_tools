"""Audit probe: nearest(direction=...) on a minus-strand A. Read-only."""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from fragmentomics_tools.dataframe import RegionDataFrame as R
from fragmentomics_tools import intervals as I


def r(d, ref="hg38"):
    return R(pd.DataFrame(d), ref=ref)


b = r({"contig": ["chr1", "chr1"], "start": [100, 800], "stop": [200, 900],
       "strand": ["+", "+"]})
for s in ("+", "-", "."):
    a = r({"contig": ["chr1"], "start": [500], "stop": [600], "strand": [s]})
    up = I.nearest(a, b, direction="upstream")
    down = I.nearest(a, b, direction="downstream")
    print(f"A strand {s}: upstream b_pos={list(up.b_pos)} downstream b_pos={list(down.b_pos)}")
print("B[0] is at lower coordinates (100-200); B[1] at higher (800-900).")
print("bedtools closest -D a: upstream of a '-' A is the HIGHER-coordinate B.")
