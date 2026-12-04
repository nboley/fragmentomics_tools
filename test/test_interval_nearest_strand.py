"""Strand semantics of ``intervals.nearest``: ``same_strand`` and ``direction``.

Reference semantics are ``bedtools closest -s`` and ``bedtools closest -D a``
(audit findings H1 and H2, docs/pending/release_2_0_0/test_audit/AUDIT.md).
Every expected value here is hand-computed from half-open coordinates:
``distance = gap + 1`` for a non-overlapping pair, where ``gap = b.start -
a.stop`` (B to the right) or ``a.start - b.stop`` (B to the left).  The
bedtools differentials live in ``test_bedtools_equivalence.py``.
"""

import os
import shutil
import subprocess

import pandas as pd
import pytest

from fragmentomics_tools.dataframe import RegionDataFrame
from fragmentomics_tools.intervals import nearest, overlap_indices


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


# ═══════════════════════════════════════════════════════════════════════
# M4: bedtools differentials for -s, -D a, -k, -io and -f -r
# ═══════════════════════════════════════════════════════════════════════
#
# These live here rather than in test_bedtools_equivalence.py, so
# `make test-equivalence` does not collect them; `make test` does, and the
# Makefile puts the env's bin/ (which holds bedtools) on PATH.

_BEDTOOLS = shutil.which("bedtools") or (
    "/home/nathanboley/miniconda3/envs/biomarker_env/bin/bedtools"
)


def _require_bedtools(request):
    if os.access(_BEDTOOLS, os.X_OK):
        return
    if request.config.getoption("--bedtools", default=False):
        pytest.fail("--bedtools was requested but bedtools was not found")
    pytest.skip("bedtools binary not found (pass --bedtools to fail instead)")


def _bedtools(args):
    r = subprocess.run([_BEDTOOLS] + args, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr[:2000]
    return [line.split("\t") for line in r.stdout.splitlines() if line]


def _write_bed6(rdf, path, prefix):
    """BED6 whose name column is the row position, so bedtools output maps
    back to ``a_pos``/``b_pos`` exactly rather than by coordinates."""
    rows = sorted(
        zip(rdf.contig, rdf.start.astype(int), rdf.stop.astype(int),
            rdf.strand, range(len(rdf))),
        key=lambda r: (r[0], r[1], r[2]),
    )
    with open(path, "w") as f:
        for contig, start, stop, strand, pos in rows:
            f.write(f"{contig}\t{start}\t{stop}\t{prefix}{pos}\t0\t{strand}\n")


# Strands on both sides include "." ; per-A distances are tie-free so
# bedtools' default `-t all` prints one row per (A, rank).
_DIFF_A = {
    "contig": ["chr1"] * 5 + ["chr2"],
    "start": [1000, 3000, 5000, 7000, 9000, 1000],
    "stop": [1100, 3100, 5100, 7100, 9100, 1100],
    "strand": ["+", "-", ".", "+", "-", "+"],
}
_DIFF_B = {
    "contig": ["chr1"] * 13 + ["chr2"],
    "start": [700, 1130, 1050, 2600, 3170, 2930, 4880, 5300, 6820, 7330,
              8700, 9200, 9100, 1500],
    "stop": [760, 1150, 1200, 2650, 3180, 2960, 4890, 5320, 6830, 7400,
             8710, 9260, 9150, 1600],
    "strand": ["-", "+", "-", "+", "-", "-", "+", ".", "-", "+",
               "+", "-", ".", "-"],
}


def _bt_closest(tmp_path, a, b, opts):
    """bedtools closest as sorted ``(a_pos, b_pos, |distance|)`` triples."""
    _write_bed6(a, tmp_path / "a.bed", "a")
    _write_bed6(b, tmp_path / "b.bed", "b")
    dist_opt = [] if "-D" in opts else ["-d"]
    out = set()
    for p in _bedtools(["closest", "-a", str(tmp_path / "a.bed"),
                        "-b", str(tmp_path / "b.bed")] + opts + dist_opt):
        a_pos = int(p[3][1:])
        if p[9] == ".":
            out.add((a_pos, None, None))
        else:
            out.add((a_pos, int(p[9][1:]), abs(int(p[-1]))))
    return out


@pytest.mark.requires_bedtools
class TestBedtoolsDifferentials:

    @pytest.mark.parametrize("opts,kwargs", [
        (["-s"], dict(same_strand=True)),
        (["-D", "a", "-id"], dict(direction="upstream")),
        (["-D", "a", "-iu"], dict(direction="downstream")),
        (["-s", "-D", "a", "-id"], dict(same_strand=True, direction="upstream")),
        (["-s", "-D", "a", "-iu"], dict(same_strand=True, direction="downstream")),
        (["-k", "2"], dict(k=2)),
        (["-k", "2", "-s"], dict(k=2, same_strand=True)),
        (["-k", "2", "-D", "a", "-iu"], dict(k=2, direction="downstream")),
        (["-io"], dict(ignore_overlaps=True)),
        (["-io", "-s"], dict(ignore_overlaps=True, same_strand=True)),
        (["-io", "-D", "a", "-id"], dict(ignore_overlaps=True, direction="upstream")),
    ])
    def test_closest_row_set(self, request, tmp_path, opts, kwargs):
        _require_bedtools(request)
        a, b = _rdf(_DIFF_A), _rdf(_DIFF_B)
        bt = _bt_closest(tmp_path, a, b, opts)
        assert len(bt) >= len(a)  # every A row reported, matched or not
        ours = set(_triples(nearest(a, b, **kwargs)))
        assert ours == bt, (
            f"bedtools-only {sorted(bt - ours, key=str)}, "
            f"ours-only {sorted(ours - bt, key=str)}"
        )

    @pytest.mark.parametrize("opts,kwargs,n_expected", [
        (["-f", "0.5"], dict(min_frac_a=0.5), 2),
        (["-f", "0.5", "-r"], dict(min_frac_a=0.5, reciprocal=True), 1),
    ])
    def test_intersect_fraction_nonzero(self, request, tmp_path, opts, kwargs,
                                        n_expected):
        """A 100-200. B0 150-260: overlap 50 = 0.5 of A, 50/110 < 0.5 of B.
        B1 120-220: overlap 80, >= 0.5 of both. B2 190-400: overlap 10.
        So -f 0.5 keeps B0 and B1; -f 0.5 -r keeps only B1."""
        _require_bedtools(request)
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200],
                  "strand": ["."]})
        b = _rdf({"contig": ["chr1"] * 3, "start": [150, 120, 190],
                  "stop": [260, 220, 400], "strand": ["."] * 3})
        _write_bed6(a, tmp_path / "a.bed", "a")
        _write_bed6(b, tmp_path / "b.bed", "b")
        bt = {
            (int(p[3][1:]), int(p[9][1:]))
            for p in _bedtools(["intersect", "-a", str(tmp_path / "a.bed"),
                                "-b", str(tmp_path / "b.bed"), "-wa", "-wb"]
                               + opts)
        }
        idx = overlap_indices(a, b, **kwargs)
        ours = set(zip(idx.a_pos.astype(int), idx.b_pos.astype(int)))
        assert len(bt) == n_expected
        assert ours == bt
