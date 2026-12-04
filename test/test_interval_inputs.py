"""Input-shape contracts for ``fragmentomics_tools.intervals``.

Every expected value below is hand-computed in half-open coordinates; the
``same_strand`` values were also checked against ``bedtools`` 2.31.1 ``merge -s`` / ``cluster -s``
(the CLI differential lives in ``test_bedtools_equivalence.py``).

* **Strandless rows** -- under ``same_strand=True``, ``merge`` and ``cluster`` treat a row
  whose strand is not ``+``/``-`` as having *no strand* and leave it out, as
  ``bedtools merge -s`` / ``cluster -s`` do. ``merge`` drops it; ``cluster``,
  whose result is aligned to *a*, gives it a null label.
* **Empty input** -- an empty input returns an empty result with the normal columns from
  every operation. Two constructions: a zero-row ``.iloc[[]]`` slice, and
  ``from_bed`` on an empty file, whose columns come back object-dtype.
* **Plain frames** -- a plain ``pandas.DataFrame`` carries no ref and never conflicts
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
# merge / cluster with same_strand=True on strandless rows
# ═══════════════════════════════════════════════════════════════════════

def _mixed_strands():
    """rows 0,1: overlapping '.'; rows 2,3: overlapping '+'; row 4: '-' inside 2-3.

    bedtools 2.31.1 on the same rows:
      merge -s -c 6 -o distinct  ->  chr1 300 450 +  /  chr1 360 370 -
      cluster -s                 ->  rows 2,3 share a cluster, row 4 alone,
                                     rows 0,1 absent
    """
    return _rdf({
        "contig": ["chr1"] * 5,
        "start": [100, 150, 300, 350, 360],
        "stop": [200, 250, 400, 450, 370],
        "strand": [".", ".", "+", "+", "-"],
    })


class TestSameStrandStrandless:
    def test_merge_same_strand_drops_strandless_rows(self):
        merged = merge(_mixed_strands(), same_strand=True)
        assert _coords(merged) == [
            ("chr1", 300, 450, "+"),
            ("chr1", 360, 370, "-"),
        ]

    def test_merge_without_same_strand_reports_dot(self):
        """same_strand=False: strand is ignored, so [300,450) absorbs the '-' row
        and every output strand is '.'."""
        merged = merge(_mixed_strands())
        assert _coords(merged) == [
            ("chr1", 100, 250, "."),
            ("chr1", 300, 450, "."),
        ]

    def test_merge_same_strand_all_strandless_is_empty(self):
        a = _rdf({"contig": ["chr1", "chr1"], "start": [0, 5], "stop": [10, 15],
                  "strand": [".", "."]})
        merged = merge(a, same_strand=True)
        assert len(merged) == 0
        assert list(merged.columns) == ["contig", "start", "stop", "strand"]

    def test_cluster_same_strand_nulls_strandless_rows(self):
        a = _mixed_strands()
        labels = cluster(a, same_strand=True)
        assert list(labels.index) == list(a.index)
        assert labels.isna().tolist() == [True, True, False, False, False]
        assert labels.iloc[2] == labels.iloc[3]
        assert labels.iloc[4] != labels.iloc[2]

    def test_cluster_same_strand_none_strand_is_strandless(self):
        """``None`` is no strand, as in ``_strand_mask``."""
        a = _rdf({"contig": ["chr1", "chr1"], "start": [0, 5], "stop": [10, 15],
                  "strand": [None, "+"]})
        labels = cluster(a, same_strand=True)
        assert labels.isna().tolist() == [True, False]

    def test_cluster_two_frame_same_strand_nulls_strandless_a_rows(self):
        a = _rdf({"contig": ["chr1", "chr1"], "start": [0, 100], "stop": [10, 110],
                  "strand": [".", "+"]})
        b = _rdf({"contig": ["chr1"], "start": [5], "stop": [105], "strand": ["+"]})
        labels = cluster(a, b, same_strand=True)
        assert labels.isna().tolist() == [True, False]

    def test_cluster_without_same_strand_labels_every_row(self):
        labels = cluster(_mixed_strands())
        assert not labels.isna().any()
        # rows 0,1 overlap; rows 2,3,4 overlap; the two groups are 50bp apart.
        assert labels.iloc[0] == labels.iloc[1]
        assert labels.iloc[2] == labels.iloc[3] == labels.iloc[4]
        assert labels.iloc[0] != labels.iloc[2]


# ═══════════════════════════════════════════════════════════════════════
# Empty input
# ═══════════════════════════════════════════════════════════════════════

def _one():
    return _rdf({"contig": ["chr1"], "start": [100], "stop": [200],
                 "strand": ["+"]})


def _empty_slice():
    return _one().iloc[[]]


def _empty_from_bed(tmp_path):
    path = tmp_path / "empty.bed"
    path.write_text("")
    return RegionDataFrame.from_bed(str(path), ref="hg38")


@pytest.fixture(params=["slice", "from_bed"])
def empty(request, tmp_path):
    if request.param == "slice":
        return _empty_slice()
    return _empty_from_bed(tmp_path)


_PAIR_COLS = ["a_pos", "b_pos", "overlap_bases"]


class TestEmptyInput:
    def test_from_bed_empty_really_is_object_dtype(self, tmp_path):
        """Guard that the fixture builds an object-dtype empty frame."""
        e = _empty_from_bed(tmp_path)
        assert len(e) == 0
        assert e["start"].dtype == object

    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "anti"])
    def test_overlap_indices_empty_a(self, empty, how):
        r = overlap_indices(empty, _one(), how=how)
        assert list(r.columns) == _PAIR_COLS
        if how in ("right", "outer"):
            # The one B row comes back unmatched.
            assert r["a_pos"].isna().tolist() == [True]
            assert r["b_pos"].tolist() == [0]
        else:
            assert len(r) == 0

    @pytest.mark.parametrize("how", ["right", "outer"])
    def test_overlap_indices_empty_a_matches_no_overlap(self, empty, how):
        """An unmatched B row reads the same whether A is empty or merely
        disjoint: null ``a_pos`` and null ``overlap_bases``."""
        far = _rdf({"contig": ["chr2"], "start": [0], "stop": [10]})
        r = overlap_indices(empty, _one(), how=how)
        assert r["b_pos"].tolist() == [0]
        assert r["a_pos"].isna().tolist() == [True]
        assert r["overlap_bases"].isna().tolist() == [True]
        disjoint = overlap_indices(far, _one(), how=how)
        b_only = disjoint[disjoint["a_pos"].isna()].reset_index(drop=True)
        pd.testing.assert_frame_equal(r, b_only)

    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "anti"])
    def test_overlap_indices_dtypes_match_non_empty(self, empty, how):
        """[100,200) vs disjoint chr2 [0,10): every ``how`` returns rows, so
        the non-empty dtypes are defined for each one."""
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        b = _rdf({"contig": ["chr2"], "start": [0], "stop": [10]})
        expected = list(overlap_indices(a, b, how=how).dtypes)
        assert list(overlap_indices(empty, b, how=how).dtypes) == expected
        assert list(overlap_indices(a, empty, how=how).dtypes) == expected

    def test_overlap_indices_anti_dtypes(self):
        """Non-empty ``anti``: one unmatched A row, all columns ``Int64``."""
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        b = _rdf({"contig": ["chr2"], "start": [0], "stop": [10]})
        r = overlap_indices(a, b, how="anti")
        assert [str(t) for t in r.dtypes] == ["Int64", "Int64", "Int64"]
        assert r["a_pos"].tolist() == [0]
        assert r["b_pos"].isna().tolist() == [True]
        assert r["overlap_bases"].tolist() == [0]

    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "anti"])
    def test_overlap_indices_empty_b(self, empty, how):
        r = overlap_indices(_one(), empty, how=how)
        assert list(r.columns) == _PAIR_COLS
        if how in ("left", "outer", "anti"):
            assert r["a_pos"].tolist() == [0]
            assert r["b_pos"].isna().tolist() == [True]
            assert r["overlap_bases"].tolist() == [0]
        else:
            assert len(r) == 0

    def test_overlaps_empty_a(self, empty):
        m = overlaps(empty, _one())
        assert len(m) == 0
        assert m.dtype == bool

    def test_overlaps_empty_b(self, empty):
        assert overlaps(_one(), empty).tolist() == [False]

    def test_nearest_empty_a(self, empty):
        r = nearest(empty, _one())
        assert list(r.columns) == ["a_pos", "b_pos", "distance"]
        assert len(r) == 0

    def test_nearest_empty_b(self, empty):
        """No neighbour: the A row stays, with null b_pos and distance
        (same shape as ``test_no_match_distance_null``)."""
        r = nearest(_one(), empty)
        assert list(r.columns) == ["a_pos", "b_pos", "distance"]
        assert r["a_pos"].tolist() == [0]
        assert r["b_pos"].isna().tolist() == [True]
        assert r["distance"].isna().tolist() == [True]

    def test_nearest_empty_dtypes(self, empty):
        """Empty-input ``nearest`` is ``Int64`` in every column."""
        for r in (nearest(empty, _one()), nearest(_one(), empty)):
            assert [str(t) for t in r.dtypes] == ["Int64", "Int64", "Int64"]

    @pytest.mark.parametrize("same_strand", [False, True])
    def test_merge_empty(self, empty, same_strand):
        m = merge(empty, same_strand=same_strand)
        assert len(m) == 0
        assert list(m.columns) == ["contig", "start", "stop", "strand"]
        assert m.ref == "hg38"
        expected = merge(_one(), same_strand=same_strand).dtypes
        assert list(m.dtypes) == list(expected)

    @pytest.mark.parametrize("same_strand", [False, True])
    def test_cluster_empty(self, empty, same_strand):
        c = cluster(empty, same_strand=same_strand)
        assert len(c) == 0
        assert c.name == "cluster"
        assert c.dtype == cluster(_one(), same_strand=same_strand).dtype

    @pytest.mark.parametrize("same_strand", [False, True])
    def test_cluster_two_frame_empty_a(self, empty, same_strand):
        c = cluster(empty, _one(), same_strand=same_strand)
        assert len(c) == 0
        assert c.dtype == cluster(_one(), _one(), same_strand=same_strand).dtype

    @pytest.mark.parametrize("same_strand", [False, True])
    def test_cluster_two_frame_empty_b(self, empty, same_strand):
        c = cluster(_one(), empty, same_strand=same_strand)
        assert c.tolist() == [0]
        assert c.dtype == cluster(_one(), _one(), same_strand=same_strand).dtype


# ═══════════════════════════════════════════════════════════════════════
# Plain DataFrame arguments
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
            assert r[["a_pos", "b_pos", "distance"]].astype(int).values.tolist() \
                == [[0, 0, 0]]

    def test_cluster_two_frame(self):
        a = _rdf({"contig": ["chr1"], "start": [100], "stop": [200]})
        assert cluster(a, _plain()).tolist() == [0]
        assert cluster(_plain(), a).tolist() == [0]

    def test_merge_plain_has_no_ref(self):
        m = merge(pd.DataFrame({"contig": ["chr1", "chr1"], "start": [0, 5],
                                "stop": [10, 20]}))
        assert _coords(m) == [("chr1", 0, 20, ".")]
        assert m.ref is None

    def test_merge_same_strand_plain_without_strand_column(self):
        """No strand column means every row is strandless, so nothing survives
        ``same_strand=True``."""
        m = merge(pd.DataFrame({"contig": ["chr1"], "start": [0], "stop": [10]}),
                  same_strand=True)
        assert len(m) == 0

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


# ═══════════════════════════════════════════════════════════════════════
# same_strand=True with a frame that has no strand column
# ═══════════════════════════════════════════════════════════════════════

class TestSameStrandNoStrandColumn:
    """A frame without a ``strand`` column is strandless: every row is ``.``.

    ``same_strand=True`` never matches a ``.`` row (bedtools ``-s``), so
    ``[100,200) +`` against the plain ``[150,160)`` gives no pair in either
    argument position, although the two overlap by 10bp.
    """

    @staticmethod
    def _plus():
        return _rdf({"contig": ["chr1"], "start": [100], "stop": [200],
                     "strand": ["+"]})

    def _pairs(self):
        return [(self._plus(), _plain()), (_plain(), self._plus()),
                (_plain(100, 200), _plain())]

    def test_overlap_indices_inner(self):
        for x, y in self._pairs():
            r = overlap_indices(x, y, same_strand=True)
            assert len(r) == 0

    def test_overlap_indices_left(self):
        for x, y in self._pairs():
            r = overlap_indices(x, y, how="left", same_strand=True)
            assert r["a_pos"].tolist() == [0]
            assert r["b_pos"].isna().tolist() == [True]
            assert r["overlap_bases"].tolist() == [0]

    def test_overlap_indices_anti(self):
        for x, y in self._pairs():
            r = overlap_indices(x, y, how="anti", same_strand=True)
            assert r["a_pos"].tolist() == [0]

    def test_overlaps(self):
        for x, y in self._pairs():
            assert overlaps(x, y, same_strand=True).tolist() == [False]

    def test_nearest(self):
        """Every A row comes back once, with no neighbour."""
        for x, y in self._pairs():
            r = nearest(x, y, same_strand=True)
            assert r["a_pos"].tolist() == [0]
            assert r["b_pos"].isna().tolist() == [True]
            assert r["distance"].isna().tolist() == [True]

    def test_cluster_one_frame(self):
        labels = cluster(_plain(100, 200), same_strand=True)
        assert labels.isna().tolist() == [True]

    def test_cluster_two_frame(self):
        """The ``+`` row is a cluster of its own; the plain row is in none."""
        assert cluster(self._plus(), _plain(), same_strand=True).tolist() == [0]
        assert cluster(_plain(), self._plus(), same_strand=True).isna().tolist() \
            == [True]
        assert cluster(_plain(100, 200), _plain(), same_strand=True).isna().tolist() \
            == [True]

    def test_merge(self):
        m = merge(pd.DataFrame({"contig": ["chr1", "chr1"], "start": [0, 5],
                                "stop": [10, 20]}), same_strand=True)
        assert len(m) == 0


# ═══════════════════════════════════════════════════════════════════════
# Missing strand values: every kind reads as "." in every operation
# ═══════════════════════════════════════════════════════════════════════

_MISSING_STRANDS = {
    "None": lambda: pd.Series([None, "+"], dtype=object),
    "NaN": lambda: pd.Series([float("nan"), "+"], dtype=object),
    "pd.NA": lambda: pd.Series([pd.NA, "+"], dtype=object),
    "StringDtype": lambda: pd.Series([pd.NA, "+"], dtype="string"),
    "categorical": lambda: pd.Series(pd.Categorical([None, "+"])),
}

_FRAME_KINDS = {
    "plain": lambda rows: pd.DataFrame(rows),
    "rdf": lambda rows: _rdf(rows),
}


@pytest.fixture(params=sorted(_MISSING_STRANDS))
def missing(request):
    return _MISSING_STRANDS[request.param]


@pytest.fixture(params=sorted(_FRAME_KINDS))
def frame(request):
    return _FRAME_KINDS[request.param]


def _pair(frame, missing):
    """A0 100-200 and B0 150-250 carry the missing strand; A1 300-400 and
    B1 350-450 are '+'. Only A1-B1 is a same-strand pair."""
    a = frame({"contig": ["chr1"] * 2, "start": [100, 300], "stop": [200, 400],
               "strand": missing()})
    b = frame({"contig": ["chr1"] * 2, "start": [150, 350], "stop": [250, 450],
               "strand": missing()})
    return a, b


class TestMissingStrandValues:
    """None, NaN, pd.NA (object or StringDtype) and a categorical null are
    no strand: under same_strand they match nothing, and under direction
    they orient as '+'."""

    def test_overlap_indices(self, frame, missing):
        a, b = _pair(frame, missing)
        r = overlap_indices(a, b, how="left", same_strand=True)
        assert [(int(x), None if pd.isna(y) else int(y))
                for x, y in zip(r.a_pos, r.b_pos)] == [(0, None), (1, 1)]

    def test_overlaps(self, frame, missing):
        a, b = _pair(frame, missing)
        assert list(overlaps(a, b, same_strand=True)) == [False, True]

    def test_nearest_same_strand(self, frame, missing):
        a, b = _pair(frame, missing)
        r = nearest(a, b, same_strand=True)
        assert [(int(x), None if pd.isna(y) else int(y))
                for x, y in zip(r.a_pos, r.b_pos)] == [(0, None), (1, 1)]

    def test_cluster(self, frame, missing):
        a, _ = _pair(frame, missing)
        labels = cluster(a, same_strand=True)
        assert pd.isna(labels.iloc[0])
        assert pd.notna(labels.iloc[1])

    def test_merge(self, frame, missing):
        a, _ = _pair(frame, missing)
        merged = merge(a, same_strand=True)
        assert [(r.contig, int(r.start), int(r.stop), str(r.strand))
                for r in merged.itertuples()] == [("chr1", 300, 400, "+")]

    def test_nearest_direction(self, frame, missing):
        """A 500-600 with no strand orients as '+': upstream is lower.
        B0 100-200 (gap 300 -> 301), B1 800-900 (gap 200 -> 201)."""
        a = frame({"contig": ["chr1"], "start": [500], "stop": [600],
                   "strand": missing().iloc[:1]})
        b = frame({"contig": ["chr1"] * 2, "start": [100, 800],
                   "stop": [200, 900], "strand": ["+", "-"]})
        up = nearest(a, b, direction="upstream")
        down = nearest(a, b, direction="downstream")
        assert list(zip(up.b_pos, up.distance)) == [(0, 301)]
        assert list(zip(down.b_pos, down.distance)) == [(1, 201)]
