"""U5a (geometry.py, behaviour-preserving): one strand_aware branch in
_shift_boundaries. U5b lives in u5b_empty_discard.py."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/geometry.py"
s = p.read_text()
reps = [
("""    if strand_aware:
        neg_mask = rdf.strand == "-"

    new_starts = rdf.start + left
    if strand_aware:
        new_starts[neg_mask] = rdf.loc[neg_mask, "start"] - right

    new_stops = rdf.stop + right
    if strand_aware:
        new_stops[neg_mask] = rdf.loc[neg_mask, "stop"] - left
""", """    new_starts = rdf.start + left
    new_stops = rdf.stop + right
    if strand_aware:
        neg_mask = rdf.strand == "-"
        new_starts[neg_mask] = rdf.loc[neg_mask, "start"] - right
        new_stops[neg_mask] = rdf.loc[neg_mask, "stop"] - left
"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
p.write_text(s)
print("u5 ok")
