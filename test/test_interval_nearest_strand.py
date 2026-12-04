"""Strand semantics of ``intervals.nearest``: ``same_strand`` and ``direction``.

Reference semantics are ``bedtools closest -s`` and ``bedtools closest -D a``
(audit findings H1 and H2, docs/pending/release_2_0_0/test_audit/AUDIT.md).
Every expected value here is hand-computed from half-open coordinates:
``distance = gap + 1`` for a non-overlapping pair, where ``gap = b.start -
a.stop`` (B to the right) or ``a.start - b.stop`` (B to the left).  The
bedtools differentials live in ``test_bedtools_equivalence.py``.
"""

import pandas as pd

from fragmentomics_tools.dataframe import RegionDataFrame
from fragmentomics_tools.intervals import nearest


def _rdf(rows, ref="hg38"):
    return RegionDataFrame(pd.DataFrame(rows), ref=ref)


def _triples(result):
    """``(a_pos, b_pos, distance)`` with nulls as ``None``, in result order."""
    out = []
    for a_pos, b_pos, dist in zip(result.a_pos, result.b_pos, result.distance):
        out.append((
            int(a_pos),
            None if pd.isna(b_pos) else int(b_pos),
            None if pd.isna(dist) else int(dist),
        ))
    return out


# ═══════════════════════════════════════════════════════════════════════
# H1: same_strand must search among same-strand B, not filter afterwards
# ═══════════════════════════════════════════════════════════════════════


class TestNearestSameStrand:

    def test_skips_closer_opposite_strand(self):
        """The audit probe. B0 is closer but on the opposite strand.

        A 1000-1100 +; B0 1100-1150 - (book-ended); B1 1200-1300 +.
        B1 gap = 1200 - 1100 = 100, so distance 101.
        """
        a = _rdf({"contig": ["chr1"], "start": [1000], "stop": [1100],
                  "strand": ["+"]})
        b = _rdf({"contig": ["chr1", "chr1"], "start": [1100, 1200],
                  "stop": [1150, 1300], "strand": ["-", "+"]})
        assert _triples(nearest(a, b, same_strand=True)) == [(0, 1, 101)]

    def test_minus_strand_a(self):
        """A 500-600 -; B0 100-200 + (gap 300); B1 800-900 - (gap 200).

        Without strand B1 is closest anyway; put a closer + B in between to
        make the strand rule decide: B2 610-620 + (gap 10).
        """
        a = _rdf({"contig": ["chr1"], "start": [500], "stop": [600],
                  "strand": ["-"]})
        b = _rdf({"contig": ["chr1"] * 3, "start": [100, 800, 610],
                  "stop": [200, 900, 620], "strand": ["+", "-", "+"]})
        assert _triples(nearest(a, b, same_strand=True)) == [(0, 1, 201)]

    def test_unmatched_a_keeps_null_row(self):
        """No same-strand B exists: the A row stays, with null b_pos/distance."""
        a = _rdf({"contig": ["chr1"], "start": [1000], "stop": [1100],
                  "strand": ["+"]})
        b = _rdf({"contig": ["chr1"], "start": [1200], "stop": [1300],
                  "strand": ["-"]})
        assert _triples(nearest(a, b, same_strand=True)) == [(0, None, None)]

    def test_unstranded_never_matches(self):
        """bedtools -s: '.' matches nothing, not even another '.'."""
        a = _rdf({"contig": ["chr1", "chr1"], "start": [1000, 5000],
                  "stop": [1100, 5100], "strand": [".", "+"]})
        b = _rdf({"contig": ["chr1", "chr1"], "start": [1200, 5200],
                  "stop": [1300, 5300], "strand": [".", "."]})
        assert _triples(nearest(a, b, same_strand=True)) == [
            (0, None, None), (1, None, None),
        ]

    def test_mixed_strands_positions_map_back(self):
        """Several A rows on both strands in one call.

        A0 1000-1100 +: + B are B1 (gap 1200-1100=100 -> 101), B3 (gap 4000-1100).
        A1 3000-3100 -: - B are B0 (gap 3000-1150=1850 -> 1851), B2 (gap 3150-3100=50 -> 51).
        A2 2000-2100 +: B1 gap 2000-1300=700 -> 701; B3 gap 4000-2100=1900.
        """
        a = _rdf({"contig": ["chr1"] * 3, "start": [1000, 3000, 2000],
                  "stop": [1100, 3100, 2100], "strand": ["+", "-", "+"]})
        b = _rdf({"contig": ["chr1"] * 4, "start": [1100, 1200, 3150, 4000],
                  "stop": [1150, 1300, 3200, 4100],
                  "strand": ["-", "+", "-", "+"]})
        assert _triples(nearest(a, b, same_strand=True)) == [
            (0, 1, 101), (1, 2, 51), (2, 1, 701),
        ]

    def test_k2_same_strand(self):
        """k=2 returns the two nearest SAME-strand B.

        A 1000-1100 +. B0 900-950 - (gap 50), B1 1150-1160 + (gap 50 -> 51),
        B2 1300-1400 + (gap 200 -> 201), B3 1105-1110 - (gap 5).
        """
        a = _rdf({"contig": ["chr1"], "start": [1000], "stop": [1100],
                  "strand": ["+"]})
        b = _rdf({"contig": ["chr1"] * 4, "start": [900, 1150, 1300, 1105],
                  "stop": [950, 1160, 1400, 1110],
                  "strand": ["-", "+", "+", "-"]})
        assert _triples(nearest(a, b, k=2, same_strand=True)) == [
            (0, 1, 51), (0, 2, 201),
        ]


# ═══════════════════════════════════════════════════════════════════════
# H2: direction is relative to A's strand (bedtools closest -D a)
# ═══════════════════════════════════════════════════════════════════════

# B0 sits at LOWER coordinates than A (gap 500 - 200 = 300 -> 301),
# B1 at HIGHER coordinates (gap 800 - 600 = 200 -> 201).
_B_LO_HI = {"contig": ["chr1", "chr1"], "start": [100, 800],
            "stop": [200, 900], "strand": ["+", "-"]}


def _a(strand):
    return _rdf({"contig": ["chr1"], "start": [500], "stop": [600],
                 "strand": [strand]})


class TestNearestDirection:

    def test_plus_upstream_is_lower(self):
        assert _triples(nearest(_a("+"), _rdf(_B_LO_HI),
                                direction="upstream")) == [(0, 0, 301)]

    def test_plus_downstream_is_higher(self):
        assert _triples(nearest(_a("+"), _rdf(_B_LO_HI),
                                direction="downstream")) == [(0, 1, 201)]

    def test_minus_upstream_is_higher(self):
        """On '-', upstream means higher coordinates (bedtools -D a -id)."""
        assert _triples(nearest(_a("-"), _rdf(_B_LO_HI),
                                direction="upstream")) == [(0, 1, 201)]

    def test_minus_downstream_is_lower(self):
        assert _triples(nearest(_a("-"), _rdf(_B_LO_HI),
                                direction="downstream")) == [(0, 0, 301)]

    def test_unstranded_is_treated_as_plus(self):
        """bedtools -D a treats a '.' A as '+'."""
        b = _rdf(_B_LO_HI)
        assert _triples(nearest(_a("."), b, direction="upstream")) == [(0, 0, 301)]
        assert _triples(nearest(_a("."), b, direction="downstream")) == [(0, 1, 201)]

    def test_mixed_strands_one_call(self):
        """'+', '-' and '.' A rows in one frame each get their own orientation."""
        a = _rdf({"contig": ["chr1"] * 3, "start": [500] * 3, "stop": [600] * 3,
                  "strand": ["+", "-", "."]})
        assert _triples(nearest(a, _rdf(_B_LO_HI), direction="upstream")) == [
            (0, 0, 301), (1, 1, 201), (2, 0, 301),
        ]

    def test_overlap_is_neither_side(self):
        """An overlapping B is reported in both directions, distance 0."""
        b = _rdf({"contig": ["chr1"], "start": [550], "stop": [650],
                  "strand": ["+"]})
        for d in ("upstream", "downstream"):
            assert _triples(nearest(_a("-"), b, direction=d)) == [(0, 0, 0)]

    def test_with_same_strand(self):
        """'-' A, upstream, same strand: B1 is '-' and higher -> B1.

        Downstream of a '-' A is lower; the only lower B is '+' -> no match.
        """
        b = _rdf(_B_LO_HI)
        assert _triples(nearest(_a("-"), b, direction="upstream",
                                same_strand=True)) == [(0, 1, 201)]
        assert _triples(nearest(_a("-"), b, direction="downstream",
                                same_strand=True)) == [(0, None, None)]
