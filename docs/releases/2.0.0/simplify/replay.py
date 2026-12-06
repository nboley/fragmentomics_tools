"""Replay every work unit from a fresh copy of HEAD (b3ece21) and measure each.

    python replay.py            # writes replay/, prints per-unit deltas
The result must be byte-identical to proto/ (checked at the end).
"""
import filecmp
import pathlib
import shutil
import subprocess
import sys

S = pathlib.Path("/efs/analytics/nathanboley/em_evidence/version_2/simplify")
PY = sys.executable
src = (S.parent / "loc/loc.py").read_text()
ns = {}
exec(src.split("root = ")[0], ns)
counts = ns["counts"]
FILES = ["dataframe.py", "geometry.py", "intervals.py", "annotation.py", "fldist.py",
         "region.py", "fragment_array/fragment_array.py"]
BASE = sys.argv[1] if len(sys.argv) > 1 else "head"
OUT = sys.argv[2] if len(sys.argv) > 2 else "replay"
UNITS = [
    ("U1 imports", ["u1_imports.py"]),
    ("U2 dead code", ["u2_region_dead.py", "u2_fa_dead.py"]),
    ("U3 geometry delegation", ["u3_geometry_delegation.py"]),
    ("U4 dataframe duplication", ["u4_dataframe_dup.py"]),
    ("U5 geometry _shift_boundaries", ["u5_geometry.py"]),
    ("U6 intervals", ["u6_intervals.py"]),
    ("U7 fragment_array", ["u7_fragment_array.py"]),
    ("P1 prose layer 2", ["p1_prose_layer2.py"]),
    ("P2 prose core", ["p2_prose_core.py"]),
]


def measure(root):
    per = {f: counts(root / "fragmentomics_tools" / f)[:2] for f in FILES}
    return per, sum(v[0] for v in per.values()), sum(v[1] for v in per.values())


R = S / OUT
shutil.rmtree(R, ignore_errors=True)
shutil.copytree(S / BASE / "fragmentomics_tools", R / "fragmentomics_tools")
per0, c0, p0 = measure(R)
print(f"{BASE:32s} code={c0:5d} prose={p0:5d}")
prev = per0
for name, scripts in UNITS:
    for sc in scripts:
        subprocess.run([PY, str(S / "proto_edits" / sc), str(R)], check=True, capture_output=True)
    per, c, p = measure(R)
    files = ", ".join(
        f"{f.split('/')[-1]} {per[f][0]-prev[f][0]:+d}/{per[f][1]-prev[f][1]:+d}"
        for f in FILES if per[f] != prev[f])
    print(f"{name:32s} code={c:5d} prose={p:5d}   [{files}]")
    prev = per
same = all(filecmp.cmp(R / "fragmentomics_tools" / f, S / "proto" / "fragmentomics_tools" / f, shallow=False)
           for f in FILES)
print("replay == proto:", same)
# U5b measured alone on top (owner nod required: empty-frame behaviour changes)
R2 = S / (OUT + "_u5b")
shutil.rmtree(R2, ignore_errors=True)
shutil.copytree(R, R2)
subprocess.run([PY, str(S / "proto_edits" / "u5b_empty_discard.py"), str(R2)], check=True, capture_output=True)
per, c2, p2 = measure(R2)
print(f"{'U5b (owner nod) on top':32s} code={c2:5d} prose={p2:5d}")
