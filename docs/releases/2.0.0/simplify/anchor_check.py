"""Count each review-mutant anchor in a source tree (default: the v2 export).

Usage: python anchor_check.py [ROOT]
A simplification must not turn a count-1 anchor into 0 or 2 unless the plan
re-points that mutant. Reads the four harness files without running them.
"""
import sys, pathlib
E = pathlib.Path("/efs/analytics/nathanboley/em_evidence/version_2")
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else E / "simplify/v2")

def load(path, key, cut):
    src = (E / path).read_text()
    ns = {"__name__": "x"}
    exec(src.split(cut)[0], ns)
    return ns[key]

harness = {
    "ref_phase_review": load("ref_phase_review/mutants.py", "M", "\nARGS = "),
    "ref_fix": load("ref_fix/mutants_fix.py", "M", "\nARGS = "),
    "4a_ii": load("4a_ii/mutants.py", "MUTANTS", "\nonly = "),
}
src = (E / "4a_ii_review/mutants_review.py").read_text()
ns = {}
exec(src.split("\n# The implementer")[0], ns)
harness["4a_ii_review"] = ns["MUTANTS"]
for h, muts in harness.items():
    for name, (path, old, new) in muts.items():
        p = root / path
        n = p.read_text().count(old) if p.exists() else -1
        print(f"{h:17s} {name:45s} {path.split('/')[-1]:20s} count={n}")
