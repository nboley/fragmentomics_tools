"""U5b (geometry.py) -- OWNER NOD REQUIRED, not behaviour-preserving.

resize_regions' discard block re-implements _valid_regions_mask (De Morgan
equivalent on every non-empty frame). On an EMPTY frame with
discard_invalid_resizes=True the current code raises TypeError (`~None`,
probes/probe_edges.log); after this unit it returns the empty frame."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/geometry.py"
s = p.read_text()
a = """    if discard_invalid_resizes:
        ok = (new_start - discard_buffer_bp) >= 0
        filter = None
        for contig in sorted(set(rdf.contig)):
            max_len = CONTIG_LENGTHS[rdf.ref][contig]
            contig_bad = ((new_stop + discard_buffer_bp) > max_len) & (
                rdf.contig == contig
            )
            if filter is None:
                filter = contig_bad
            else:
                filter = filter | contig_bad
        ok = ok & ~filter

        rdf = rdf.loc[ok, :]"""
b = """    if discard_invalid_resizes:
        ok = _valid_regions_mask(rdf, new_start, new_stop, discard_buffer_bp)
        rdf = rdf.loc[ok, :]"""
assert s.count(a) == 1
p.write_text(s.replace(a, b))
print("u5b ok")
