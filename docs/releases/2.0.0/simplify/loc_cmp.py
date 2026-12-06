"""Code/prose per library file: main vs HEAD (b3ece21) vs proto. Uses loc.py's counts()."""
import pathlib, sys
src = pathlib.Path("/efs/analytics/nathanboley/em_evidence/version_2/loc/loc.py").read_text()
ns = {}; exec(src.split("root = ")[0], ns); counts = ns["counts"]
R = pathlib.Path("/efs/analytics/nathanboley/em_evidence/version_2/simplify")
files = ["dataframe.py", "geometry.py", "intervals.py", "annotation.py", "fldist.py", "region.py", "fragment_array/fragment_array.py"]
trees = sys.argv[1:] or ["main", "head", "proto"]
tot = {t: [0, 0] for t in trees}
print(f"{'file':34s} " + " ".join(f"{t+' code':>11s} {t+' prose':>11s}" for t in trees))
for f in files:
    row = []
    for t in trees:
        p = R / t / "fragmentomics_tools" / f
        c, pr, _ = counts(p) if p.exists() else (0, 0, 0)
        tot[t][0] += c; tot[t][1] += pr; row += [c, pr]
    print(f"{f:34s} " + " ".join(f"{x:11d}" for x in row))
print(f"{'TOTAL':34s} " + " ".join(f"{tot[t][0]:11d} {tot[t][1]:11d}" for t in trees))
