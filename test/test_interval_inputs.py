"""Input-shape contracts for ``fragmentomics_tools.intervals``.

Audit findings M3, M6 and M7 (``docs/pending/release_2_0_0/test_audit/AUDIT.md``).
Every expected value below is hand-computed in half-open coordinates; the M3
values were also checked against ``bedtools`` 2.31.1 ``merge -s`` / ``cluster -s``
(the CLI differential lives in ``test_bedtools_equivalence.py``).

* **M3** -- under ``same_strand=True``, ``merge`` and ``cluster`` treat a row
  whose strand is not ``+``/``-`` as having *no strand* and leave it out, as
  ``bedtools merge -s`` / ``cluster -s`` do. ``merge`` drops it; ``cluster``,
  whose result is aligned to *a*, gives it a null label.
* **M6** -- an empty input returns an empty result with the normal columns from
  every operation. Two constructions: a zero-row ``.iloc[[]]`` slice, and
  ``from_bed`` on an empty file, whose columns come back object-dtype.
* **M7** -- a plain ``pandas.DataFrame`` carries no ref and never conflicts
  (ref rule; CHANGELOG B19), so it is accepted in every argument position.
"""

import pandas as pd
import pytest

from fragmentomics_tools.dataframe import RegionDataFrame
from fragmentomics_tools.intervals import (
    cluster,
    merge,
    nearest,
    overlap_indices,
    overlaps,
)


def _rdf(rows, ref="hg38"):
    return RegionDataFrame(pd.DataFrame(rows), ref=ref)


def _coords(df):
    return [
        (r.contig, int(r.start), int(r.stop), r.strand)
        for r in df.itertuples()
    ]


# ═══════════════════════════════════════════════════════════════════════
# M7 — plain DataFrame arguments
# ═══════════════════════════════════════════════════════════════════════

def _plain(start=150, stop=160, strand=None):
    d = {"contig": ["chr1"], "start": [start], "stop": [stop]}
    if strand is not None:
        d["strand"] = [strand]
    return pd.DataFrame(d)


class TestPlainDataFrame:
    """[100,200) vs [150,160): overlap 10bp, nearest distance 0."""

    @pytest.mark.parametrize("ref", ["hg38", "hg19"])
    def test_overlap_indices_either_side(self, ref):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]}, ref=ref)
        for x, y in [(a, _plain()), (_plain(), a)]:
            r = overlap_indices(x, y)
            assert r[["a_pos", "b_pos", "overlap_bases"]].astype(int).values.tolist() \
                == [[0, 0, 10]]

    def test_overlap_indices_both_plain(self):
        a = _plain(100, 200)
        r = overlap_indices(a, _plain())
        assert r["overlap_bases"].astype(int).tolist() == [10]

    def test_overlaps(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        assert overlaps(a, _plain()).tolist() == [True]
        assert overlaps(_plain(), a).tolist() == [True]

    def test_nearest(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        for x, y in [(a, _plain()), (_plain(), a)]:
            r = nearest(x, y)
            assert int(r["distance"].iloc[0]) == 0

    def test_cluster_two_frame(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        assert len(cluster(a, _plain())) == 1
        assert len(cluster(_plain(), a)) == 1

    def test_merge_plain_has_no_ref(self):
        m = merge(pd.DataFrame({"contig": ["chr1", "chr1"], "start": [0, 5],
                                "stop": [10, 20]}))
        assert _coords(m) == [("chr1", 0, 20, ".")]
        assert m.ref is None

    def test_same_strand_plain_with_strand_column(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200],
                  "strand": ["+"]})
        assert overlaps(a, _plain(strand="+"), same_strand=True).tolist() == [True]
        assert overlaps(a, _plain(strand="-"), same_strand=True).tolist() == [False]

    def test_plain_frame_with_ref_column_has_no_ref(self):
        """A ``ref`` COLUMN is data, not a ref (as in ``_raise_if_mixed_refs``)."""
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]}, ref="hg38")
        p = _plain().assign(ref="hg19")
        assert overlaps(a, p).tolist() == [True]

    def test_ref_mismatch_still_raises_between_rdfs(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]}, ref="hg38")
        b = _rdf({"contig": ["chr1"], "start": [150], "stop": [250]}, ref="hg19")
        with pytest.raises(ValueError, match="hg19"):
            overlaps(a, b)
