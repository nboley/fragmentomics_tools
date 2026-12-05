"""Regression tests for RegionDataFrame operations that failed silently.

Both bugs covered here returned plausible-looking results rather than raising,
so nothing downstream could have noticed. They use synthetic in-memory data on
purpose, so they do not depend on any external fixture.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from fragmentomics_tools.dataframe import RegionDataFrame, SampleAndRegionDataFrame
from fragmentomics_tools.fragment_array import RegionFragmentArray
from fragmentomics_tools.intervals import merge, overlap_indices, overlaps
from fragmentomics_tools.region import Region


@pytest.fixture
def blacklist_bed():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "blacklist.bed")
        with open(path, "w") as fh:
            fh.write("chr1\t150\t180\n")
            fh.write("chr1\t500\t520\n")
        yield path


class TestMerge:
    """Test the new intervals.merge function."""

    def test_merge_does_not_produce_all_nan_columns(self):
        rdf = RegionDataFrame(
            pd.DataFrame(
                {
                    "contig": ["chr1", "chr1", "chr2"],
                    "start": [100, 150, 500],
                    "stop": [200, 300, 600],
                    "strand": ["+", "+", "-"],
                    "name": ["a", "b", "c"],
                    "score": [1.5, 2.5, 3.5],
                }
            ),
            ref="hg38",
        )
        merged = merge(rdf)
        all_nan = [c for c in merged.columns if merged[c].isna().all()]
        assert all_nan == [], f"columns became all-NaN after merge: {all_nan}"

    def test_merge_collapses_overlapping_regions(self):
        rdf = RegionDataFrame(
            pd.DataFrame(
                {
                    "contig": ["chr1", "chr1", "chr2"],
                    "start": [100, 150, 500],
                    "stop": [200, 300, 600],
                }
            ),
            ref="hg38",
        )
        merged = merge(rdf)

        # chr1:100-200 and chr1:150-300 overlap and collapse into one interval
        assert len(merged) == 2
        chr1 = merged[merged.contig == "chr1"]
        assert len(chr1) == 1
        assert int(chr1.iloc[0]["start"]) == 100
        assert int(chr1.iloc[0]["stop"]) == 300


class TestSplitOnColumn:
    def test_splits_on_the_named_column(self):
        rdf = RegionDataFrame(
            pd.DataFrame(
                {
                    "contig": ["chr1", "chr2", "chr3"],
                    "start": [100, 200, 300],
                    "stop": [150, 250, 350],
                    "group": ["a", "b", "c"],
                }
            ),
            ref="hg38",
        )
        g1, g2 = rdf.split_on_column("group", [["a"], ["b", "c"]])

        assert sorted(g1["group"]) == ["a"]
        assert sorted(g2["group"]) == ["b", "c"]


class TestAttachBlacklistRegions:
    def test_attaches_blacklist_coordinates_not_query_coordinates(
        self, blacklist_bed
    ):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        out = rdf.attach_blacklist_regions(blacklist_bed)

        attached = list(out["blacklist_regions"])[0]
        assert len(attached) == 1
        region = attached[0]
        assert (region.start, region.stop) == (150, 180), (
            f"expected the blacklist interval chr1:150-180, got "
            f"chr1:{region.start}-{region.stop}"
        )

    def test_non_overlapping_region_gets_empty(self, blacklist_bed):
        rdf = RegionDataFrame(
            pd.DataFrame(
                {"contig": ["chr1", "chr1"], "start": [100, 900], "stop": [200, 950]}
            ),
            ref="hg38",
        )
        out = rdf.attach_blacklist_regions(blacklist_bed)

        by_start = {int(r["start"]): r["blacklist_regions"] for _, r in out.iterrows()}
        # chr1:100-200 overlaps chr1:150-180
        assert len(by_start[100]) == 1
        # chr1:900-950 overlaps nothing
        assert by_start[900] == ""

    def test_multiple_blacklist_hits_are_all_attached(self, blacklist_bed):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [600]}),
            ref="hg38",
        )
        out = rdf.attach_blacklist_regions(blacklist_bed)

        attached = list(out["blacklist_regions"])[0]
        spans = sorted((r.start, r.stop) for r in attached)
        assert spans == [(150, 180), (500, 520)]

    def test_does_not_mutate_self(self, blacklist_bed):
        """attach_blacklist_regions must always return a new frame."""
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        assert "blacklist_regions" not in rdf.columns
        out = rdf.attach_blacklist_regions(blacklist_bed)
        assert "blacklist_regions" in out.columns
        assert "blacklist_regions" not in rdf.columns

    def test_empty_blacklist(self):
        """No overlaps: every row gets empty string."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "empty.bed")
            with open(path, "w") as fh:
                fh.write("chrX\t9000\t9999\n")
            rdf = RegionDataFrame(
                pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
                ref="hg38",
            )
            out = rdf.attach_blacklist_regions(path)
            assert out["blacklist_regions"].iloc[0] == ""


class TestEqSemantics:
    """I10: __eq__ used to return a scalar bool, breaking the pandas contract
    for element-wise comparison and making instances unhashable."""

    def test_eq_returns_elementwise(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        result = rdf == rdf
        assert isinstance(result, pd.DataFrame), (
            f"expected DataFrame from ==, got {type(result).__name__}"
        )

    def test_equals_rdf_compares_regions(self):
        rdf1 = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        rdf2 = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        rdf3 = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [300]}),
            ref="hg38",
        )
        assert rdf1.equals_rdf(rdf2)
        assert not rdf1.equals_rdf(rdf3)


class TestCenterOnSummit:
    def test_summit_at_stop_is_rejected(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"], "start": [100], "stop": [200], "summit": [200]
            }),
            ref="hg38",
        )
        with pytest.raises(ValueError, match="summits must either be within"):
            rdf.center_on_summit()

    def test_summit_inside_region_works(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"], "start": [100], "stop": [200], "summit": [150]
            }),
            ref="hg38",
        )
        result = rdf.center_on_summit()
        assert "summit" not in result.columns
        assert int(result.stop.iloc[0]) - int(result.start.iloc[0]) == 100

    def test_does_not_mutate_self(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"], "start": [100], "stop": [200], "summit": [120]
            }),
            ref="hg38",
        )
        original_start = int(rdf.start.iloc[0])
        result = rdf.center_on_summit()
        assert int(rdf.start.iloc[0]) == original_start
        assert int(result.start.iloc[0]) != original_start


class TestCenterOnSummitStrand:
    """D14: a summit lands at the same 5'->3' index on every strand.

    The fixture holds every strand at both even and odd ``L``, so the
    minus-strand even-``L`` case -- the only one that differs from the
    strand-blind formula -- is always reached.
    """

    SUMMIT = 1000

    @staticmethod
    def _rdf(strand, length, offset_branch):
        start = 1000 - 37
        summit = TestCenterOnSummitStrand.SUMMIT
        return RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"], "start": [start],
                "stop": [start + length], "strand": [strand],
                "summit": [summit - start if offset_branch else summit],
            }),
            ref="hg38",
        )

    @classmethod
    def _oriented_index(cls, strand, length, offset_branch):
        out = cls._rdf(strand, length, offset_branch).center_on_summit()
        start, stop = int(out.start.iloc[0]), int(out.stop.iloc[0])
        assert stop - start == length
        if strand == "-":
            return stop - 1 - cls.SUMMIT
        return cls.SUMMIT - start

    @pytest.mark.parametrize("offset_branch", [False, True])
    @pytest.mark.parametrize("length", [100, 101, 200, 201])
    def test_oriented_summit_index_equal_across_strands(
        self, length, offset_branch
    ):
        idx = {
            s: self._oriented_index(s, length, offset_branch)
            for s in ("+", "-", ".")
        }
        assert len(set(idx.values())) == 1, idx

    @pytest.mark.parametrize("offset_branch", [False, True])
    @pytest.mark.parametrize("length", [100, 101, 200, 201])
    @pytest.mark.parametrize("strand", ["+", "."])
    def test_plus_and_strandless_match_old_formula(
        self, strand, length, offset_branch
    ):
        out = self._rdf(strand, length, offset_branch).center_on_summit()
        assert int(out.start.iloc[0]) == self.SUMMIT - length // 2


class TestGeometryFamilyHasNoInplace:
    """Owner, 2026-12-01: `inplace` is dropped from the geometry family.
    Layer 2 computes on a copy and refuses before any row changes, which an
    in-place mutation would contradict."""

    CALLS = [
        ("center_on_summit", (), True),
        ("_resize_region_boundaries", (), True),
        ("expand_regions", (1, 1), True),
        ("truncate_regions", (1, 1), True),
        ("resize_regions", (50,), True),
        ("center_regions_on_tf_motif", (["CTCF"],), False),  # method only
    ]

    PARAMS = [(n, a, v) for n, a, has_free in CALLS
              for v in (("method", "free") if has_free else ("method",))]

    @pytest.mark.parametrize("name,args,via", PARAMS,
                             ids=[f"{n}-{v}" for n, _, v in PARAMS])
    def test_inplace_is_rejected(self, name, args, via):
        from fragmentomics_tools import geometry

        frame = mixed_rdf()
        frame["summit"] = frame.start + 1
        before = frame.copy()
        if via == "method":
            fn = getattr(frame, name)
        else:
            fn = lambda *a, **k: getattr(geometry, name)(frame, *a, **k)
        with pytest.raises(TypeError, match="inplace"):
            fn(*args, inplace=True)
        pd.testing.assert_frame_equal(pd.DataFrame(frame), pd.DataFrame(before))


class TestResizeSeriesNewSize:
    """A Series new_size must carry the frame's exact index, or it raises."""

    @staticmethod
    def _rdf(index):
        return RegionDataFrame(
            pd.DataFrame(
                {"contig": ["chr1"] * 3, "start": [1000, 2000, 3000],
                 "stop": [1100, 2200, 3300], "strand": ["+"] * 3},
                index=index,
            ),
            ref="hg38",
        )

    def test_identical_index_passes(self):
        rdf = self._rdf([0, 1, 2])
        out = rdf.resize_regions(pd.Series([10, 20, 30], index=rdf.index))
        assert list(out.stop - out.start) == [10, 20, 30]

    def test_identical_duplicate_labels_pass(self):
        rdf = self._rdf([0, 0, 1])
        out = rdf.resize_regions(64 * (rdf.region_lengths // 64))
        assert list(out.stop - out.start) == [64, 192, 256]

    @pytest.mark.parametrize("cls", [RegionDataFrame, SampleAndRegionDataFrame])
    def test_reordered_index_raises_naming_both_remedies(self, cls):
        rdf = self._rdf([0, 1, 2])
        if cls is SampleAndRegionDataFrame:
            rdf = SampleAndRegionDataFrame(
                pd.DataFrame(rdf).assign(sample_id="s"), ref="hg38"
            )
        sizes = pd.Series([10, 20, 30], index=[2, 1, 0])
        with pytest.raises(ValueError) as exc:
            rdf.resize_regions(sizes)
        assert ".to_numpy()" in str(exc.value)
        assert ".reindex(rdf.index)" in str(exc.value)

    @pytest.mark.parametrize(
        "sizes", [[10, 20, 30], (10, 20, 30), np.array([10, 20, 30])]
    )
    def test_positional_sequences_unchanged(self, sizes):
        rdf = self._rdf([2, 1, 0])
        out = rdf.resize_regions(sizes)
        assert list(out.stop - out.start) == [10, 20, 30]


class TestOverlapsWithMissingContig:
    """Replacing the old TestOverlapsRdf with the new API."""

    def test_missing_contig_returns_false(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1", "chr2"],
                "start": [100, 200],
                "stop": [200, 300],
            }),
            ref="hg38",
        )
        query = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [150], "stop": [250]}),
            ref="hg38",
        )
        result = overlaps(rdf, query)
        assert list(result) == [True, False]


class TestAndAndConcat:
    def test_concat_empty_raises_valueerror(self):
        with pytest.raises(ValueError, match="at least one"):
            RegionDataFrame.concat([])

    def test_concat_preserves_data(self):
        rdf1 = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        rdf2 = RegionDataFrame(
            pd.DataFrame({"contig": ["chr2"], "start": [300], "stop": [400]}),
            ref="hg38",
        )
        result = RegionDataFrame.concat([rdf1, rdf2])
        assert len(result) == 2
        assert isinstance(result, RegionDataFrame)


def _concat_frame(cls, ref):
    if cls is RegionDataFrame:
        return mixed_rdf(ref)
    return SampleAndRegionDataFrame(
        pd.DataFrame(mixed_rdf(ref)).assign(sample_id="s"), ref=ref)


@pytest.mark.parametrize("cls", [RegionDataFrame, SampleAndRegionDataFrame])
class TestConcatRefs:
    """Owner rule (2026-12-04): different refs raise; a plain DataFrame
    carries no ref and still concatenates."""

    def test_two_refs_raise_naming_both(self, cls):
        with pytest.raises(ValueError, match="'hg19' vs 'hg38'"):
            pd.concat([_concat_frame(cls, "hg19"), _concat_frame(cls, "hg38")])

    def test_mismatch_after_the_second_object_raises(self, cls):
        a = _concat_frame(cls, "hg19")
        with pytest.raises(ValueError, match="'hg19' vs 'hg38'"):
            pd.concat([a, a, pd.DataFrame(a), _concat_frame(cls, "hg38")])

    def test_mismatch_via_and_and_classmethod_raises(self, cls):
        a, b = _concat_frame(cls, "hg19"), _concat_frame(cls, "hg38")
        with pytest.raises(ValueError):
            a & b
        with pytest.raises(ValueError):
            cls.concat([a, b])

    # The tests below pin UNCHANGED behaviour; they pass with or without
    # the check, by design.
    def test_same_ref_concat_keeps_ref(self, cls):
        a = _concat_frame(cls, "hg19")
        out = pd.concat([a, a])
        assert type(out) is cls and out.ref == "hg19" and len(out) == 12

    def test_rdf_then_plain_df_keeps_rdf_ref(self, cls):
        a = _concat_frame(cls, "hg19")
        out = pd.concat([a, pd.DataFrame(a)])
        assert type(out) is cls and out.ref == "hg19"

    def test_merge_message_names_combine_not_only_concat(self, cls):
        """F5: merge reaches the check through concat; the message says so."""
        a, b = _concat_frame(cls, "hg19"), _concat_frame(cls, "hg38")
        with pytest.raises(ValueError, match=r"merge and join.*'hg19' vs 'hg38'"):
            a.merge(b, on=["contig", "start", "stop"])

    @pytest.mark.parametrize("plain_at", [0, 1, 2])
    def test_classmethod_concat_accepts_plain_df_anywhere(self, cls, plain_at):
        """F11: a plain DataFrame carries no ref, in any position."""
        a = _concat_frame(cls, "hg19")
        objs = [a, a]
        objs.insert(plain_at, pd.DataFrame(a))
        out = cls.concat(objs)
        assert type(out) is cls and out.ref == "hg19" and len(out) == 18

    def test_and_accepts_plain_df(self, cls):
        a = _concat_frame(cls, "hg19")
        out = a & pd.DataFrame(a)
        assert type(out) is cls and out.ref == "hg19" and len(out) == 12

    def test_classmethod_concat_mixed_refs_still_raise_past_a_plain_df(self, cls):
        a, b = _concat_frame(cls, "hg19"), _concat_frame(cls, "hg38")
        with pytest.raises(ValueError, match="'hg19' vs 'hg38'"):
            cls.concat([pd.DataFrame(a), a, b])
        with pytest.raises(ValueError, match="'hg19' vs 'hg38'"):
            a & b

    def test_plain_df_with_a_ref_column_keeps_the_rdf_ref(self, cls):
        """F6: a plain frame's `ref` COLUMN is data, not metadata (a sample
        sheet, say). concat and the cross merge init_from_rdf_and_sdf runs
        must keep the rdf's ref, not read the column as a ref."""
        a = _concat_frame(cls, "hg19")
        sheet = pd.DataFrame({"sample": ["x", "y"], "ref": ["hg38", "hg19"]})
        out = pd.concat([a, sheet])
        assert type(out) is cls and out.ref == "hg19"
        crossed = a.merge(sheet, how="cross")
        assert type(crossed) is cls and crossed.ref == "hg19"
        assert len(crossed) == 2 * len(a)

    def test_plain_df_first_returns_plain_dataframe(self, cls):
        a = _concat_frame(cls, "hg19")
        out = pd.concat([pd.DataFrame(a), a])
        assert type(out) is pd.DataFrame

    def test_plain_df_first_does_not_check_refs(self, cls):
        # Documented limit: pandas dispatches on the first object, so our
        # code never runs. Accepted by the owner; do not patch pandas.
        out = pd.concat([pd.DataFrame(_concat_frame(cls, "hg19")),
                         _concat_frame(cls, "hg19"), _concat_frame(cls, "hg38")])
        assert type(out) is pd.DataFrame


class TestLiftOver:
    def test_empty_rdf_does_not_crash(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": [], "start": [], "stop": []}),
            ref="hg38",
        )
        result = rdf.lift_over("hg19")
        assert len(result) == 0
        assert isinstance(result, RegionDataFrame)
        assert result.ref == "hg19"

    def test_failed_liftover_uses_na_not_minus_one(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chrX_FAKE"],
                "start": [100],
                "stop": [200],
                "strand": ["."],
            }),
            ref="hg38",
        )
        result = rdf.lift_over("hg19", remove_non_liftoverable_regions=False)
        assert pd.isna(result.start.iloc[0])


class TestFromBed:
    def test_empty_bed_returns_empty_rdf(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "empty.bed")
            with open(path, "w") as fh:
                pass
            rdf = RegionDataFrame.from_bed(path, ref="hg38")
            assert len(rdf) == 0
            assert isinstance(rdf, RegionDataFrame)


class TestUniqueRegions:
    def test_output_is_ascending_by_default(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr2", "chr1", "chr1"],
                "start": [200, 300, 100],
                "stop": [250, 350, 150],
            }),
            ref="hg38",
        )
        result = rdf.unique_regions()
        assert list(result.contig) == ["chr1", "chr1", "chr2"]
        assert list(result.start) == [100, 300, 200]


class TestAntiJoinReplacement:
    """Replaces TestDropOverlappingRegions — uses intervals.overlap_indices."""

    def test_works_with_non_hg38_reference(self):
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1", "chr1"],
                "start": [100, 500],
                "stop": [200, 600],
            }),
            ref="hg19",
        )
        blacklist = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [150], "stop": [250]}),
            ref="hg19",
        )
        idx = overlap_indices(rdf, blacklist, how="anti")
        kept = rdf.iloc[idx["a_pos"].values.astype(int)]
        assert len(kept) == 1
        assert int(kept.start.iloc[0]) == 500


class TestResizeBoundaryConditions:
    def test_no_warning_when_zero_discarded(self, caplog):
        import logging
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [1000], "stop": [2000]}),
            ref="hg38",
        )
        with caplog.at_level(logging.WARNING, logger="fragmentomics_tools.dataframe"):
            rdf.resize_regions(500, discard_invalid_resizes=True)
        discard_msgs = [r for r in caplog.records if "Discarded" in r.message]
        assert len(discard_msgs) == 0

    def test_truncate_beyond_region_length_raises(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [1000], "stop": [1100]}),
            ref="hg38",
        )
        with pytest.raises(ValueError, match="truncation amounts exceed"):
            rdf.truncate_regions(left_amt=60, right_amt=60)


def test_resize_regions_accepts_plain_list():
    """The bin migration routes every caller through resize_regions with
    per-row sizes; a list must behave exactly like the equivalent ndarray."""
    rdf = RegionDataFrame(
        pd.DataFrame({"contig": ["chr1"] * 3, "start": [1000, 5000, 9000],
                      "stop": [1999, 5950, 9800], "strand": ["+", "-", "-"]}),
        ref="hg38",
    )
    sizes = [900, 801, 600]
    got = rdf.copy().resize_regions(sizes)
    want = rdf.copy().resize_regions(np.array(sizes))
    pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(want))
    assert list(got["stop"] - got["start"]) == sizes


def _one_region(start, stop):
    return RegionDataFrame(
        pd.DataFrame({"contig": ["chr1"], "start": [start], "stop": [stop]}),
        ref="hg38",
    )


def _old_valid_windows(start, stop, window_size, stride):
    """Independent restatement of the deleted mode="valid" geometry: centre
    the n-window extent in the region, then tile. Kept as the reference the
    resize-then-bin migration is checked against on ragged lengths."""
    length = stop - start
    n = (length - window_size) // stride + 1
    extent = (n - 1) * stride + window_size
    s0 = start + (length - extent) // 2
    return [(s0 + i * stride, s0 + i * stride + window_size) for i in range(n)]


MIGRATION = "resize_regions(stride * (region_lengths // stride))"


def _two_regions(index):
    return RegionDataFrame(
        pd.DataFrame(
            {"contig": ["chr1", "chr2"], "start": [0, 1000], "stop": [500, 1500]},
            index=index,
        ),
        ref="hg38",
    )


class TestBinRegionsIntoWindows:
    def test_with_named_index_keeps_labels(self):
        rdf = _two_regions(pd.Index(["a", "b"], name="site"))
        rv = rdf.bin_regions_into_windows(250)
        assert rv.index.name == "site"
        assert list(rv.index) == ["a", "a", "b", "b"]
        assert list(rv["start"]) == [0, 250, 1000, 1250]
        assert list(rv["stop"]) == [250, 500, 1250, 1500]

    def test_with_unnamed_index_keeps_labels(self):
        rdf = _two_regions(pd.Index([7, 3]))
        rv = rdf.bin_regions_into_windows(250)
        assert rv.index.name is None
        assert list(rv.index) == [7, 7, 3, 3]
        assert "index" not in rv.columns

    def test_refuses_multiindex(self):
        rdf = _two_regions(
            pd.MultiIndex.from_tuples([("s", 1), ("s", 2)], names=["x", "y"])
        )
        with pytest.raises(ValueError, match="MultiIndex"):
            rdf.bin_regions_into_windows(250)

    def test_refuses_column_named_index(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [0], "stop": [500],
                          "index": [7]}),
            ref="hg38",
        )
        with pytest.raises(ValueError, match="rename the 'index' column"):
            rdf.bin_regions_into_windows(250)

    # The pre-fix implementation emitted L / S windows, an excess of exactly
    # W / S - 1, each overhanging the region by up to W - S.
    @pytest.mark.parametrize("window_size,stride", [
        (200, 100), (400, 100), (500, 100), (400, 200), (800, 200), (1000, 1000),
        (100, 100),
    ])
    def test_count_and_fit(self, window_size, stride):
        start, stop = 1000, 2000
        L = stop - start
        result = _one_region(start, stop).bin_regions_into_windows(
            window_size=window_size, stride=stride,
        )
        n = (L - window_size) // stride + 1
        assert len(result) == n
        assert L // stride - len(result) == window_size // stride - 1
        assert ((result["stop"] - result["start"]) == window_size).all()
        assert result["start"].min() == start
        assert result["stop"].max() == stop
        assert list(result["start"]) == [start + i * stride for i in range(n)]

    def test_stride_defaults_to_window_size(self):
        result = _one_region(1000, 2000).bin_regions_into_windows(250)
        assert list(zip(result["start"], result["stop"])) == [
            (1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000)]

    def test_mode_is_gone(self):
        with pytest.raises(TypeError):
            _one_region(1000, 2000).bin_regions_into_windows(100, mode="exact")

    @staticmethod
    def _trim_then_bin(window_size, stride, strand):
        lengths = list(range(window_size, window_size + 3 * stride + 7))
        starts = [10_000 + 7 * i for i in range(len(lengths))]
        rdf = RegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"] * len(lengths),
                "start": starts,
                "stop": [s + L for s, L in zip(starts, lengths)],
                "strand": [strand] * len(lengths),
            }),
            ref="hg38",
        )
        trimmed = rdf.resize_regions(stride * (rdf.region_lengths // stride))
        binned = trimmed.bin_regions_into_windows(window_size, stride=stride)
        return starts, lengths, trimmed, binned

    @pytest.mark.parametrize("strand", ["+", "-", "."])
    @pytest.mark.parametrize("window_size,stride", [
        (100, 100), (200, 100), (400, 100), (512, 128), (512, 512), (300, 50),
        (101, 101), (15, 5),
    ])
    def test_resize_then_bin_trim_is_rc_mirror(self, window_size, stride, strand):
        """mode="valid" is replaced by resize_regions(stride * (L // stride))
        then binning. Ragged lengths, odd and even remainders, odd strides.

        The contract (owner ruling D14, 2026-12-02) is the RC-mirror
        invariant: the trim is defined in 5'->3' space, so a minus-strand
        row loses on its left what a plus-strand row loses on its right.
        Strandless rows trim as plus-strand rows.

        The old mode="valid" ignored strand and so broke this invariant; it
        is a defect, not a baseline. _old_valid_windows is compared on
        strand +/. rows whose trimmed length E is even. That is a subset of
        where the rules agree, not all of it; the bin_regions_into_windows
        docstring states where they diverge. The check documents agreement,
        not correctness.
        """
        starts, lengths, trimmed, binned = self._trim_then_bin(
            window_size, stride, strand)
        _, _, plus, _ = self._trim_then_bin(window_size, stride, "+")
        left = (trimmed["start"] - pd.Series(starts, index=trimmed.index)).to_numpy()
        plus_left = (plus["start"] - pd.Series(starts, index=plus.index)).to_numpy()
        removed = np.asarray(lengths) - stride * (np.asarray(lengths) // stride)
        plus_right = removed - plus_left
        assert ((trimmed["stop"] - trimmed["start"]).to_numpy()
                == np.asarray(lengths) - removed).all()
        assert (left >= 0).all() and (removed - left >= 0).all()
        if strand == "-":
            np.testing.assert_array_equal(left, plus_right)
        else:
            np.testing.assert_array_equal(left, plus_left)

        # The windows tile the trimmed row exactly.
        for i, row in trimmed.iterrows():
            w = binned.loc[[i]]
            assert w["start"].min() == row["start"]
            assert w["stop"].max() == row["stop"]

        # Scope of agreement with the deleted rule.
        if strand != "-":
            for i, (s, L) in enumerate(zip(starts, lengths)):
                if (L - removed[i]) % 2 == 0:
                    got = binned.loc[[i]]
                    assert list(zip(got["start"], got["stop"])) == \
                        _old_valid_windows(s, s + L, window_size, stride)

    @pytest.mark.parametrize("region_len,window_size,expected", [
        (1000, 300, [(1050, 1350), (1350, 1650), (1650, 1950)]),
        (999, 100, [(1049, 1149), (1149, 1249), (1249, 1349), (1349, 1449),
                    (1449, 1549), (1549, 1649), (1649, 1749), (1749, 1849),
                    (1849, 1949)]),
        (1000, 250, [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000)]),
    ])
    def test_resize_then_bin_stays_centred(self, region_len, window_size, expected):
        rdf = _one_region(1000, 1000 + region_len)
        result = rdf.resize_regions(
            window_size * (rdf.region_lengths // window_size)
        ).bin_regions_into_windows(window_size)
        got = [(int(a), int(b)) for a, b in zip(result["start"], result["stop"])]
        assert got == expected

    # ── preconditions: each a ValueError naming the row and the migration ──

    @staticmethod
    def _assert_refused(rdf, match, **kwargs):
        before = rdf.copy()
        with pytest.raises(ValueError, match=match) as exc:
            rdf.bin_regions_into_windows(**kwargs)
        pd.testing.assert_frame_equal(pd.DataFrame(rdf), pd.DataFrame(before))
        return str(exc.value)

    def test_window_not_multiple_of_stride_refused(self):
        self._assert_refused(_one_region(1000, 2000), "evenly divisible",
                             window_size=300, stride=200)

    def test_length_not_multiple_of_stride_refused(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1", "chr2"], "start": [1000, 5000],
                          "stop": [2000, 5950]}),
            ref="hg38",
        )
        msg = self._assert_refused(rdf, "not a multiple of stride",
                                   window_size=200, stride=100)
        assert "chr2:5000-5950" in msg and "row 1" in msg
        assert MIGRATION in msg

    def test_region_shorter_than_window_refused(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1", "chr3"], "start": [1000, 7000],
                          "stop": [2000, 7300]}),
            ref="hg38",
        )
        msg = self._assert_refused(rdf, "shorter than window_size",
                                   window_size=400, stride=100)
        assert "chr3:7000-7300" in msg and "row 1" in msg
        assert MIGRATION in msg

    def test_refusal_names_first_bad_row(self):
        # Two bad rows, so a guard reporting the last (or any) bad row fails.
        # Cannot reach: which row is named when the frame index is not 0..n-1.
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1", "chr2", "chr3"],
                          "start": [1000, 5000, 7000],
                          "stop": [2000, 5950, 7950]}),
            ref="hg38",
        )
        msg = self._assert_refused(rdf, "not a multiple of stride",
                                   window_size=200, stride=100)
        assert "chr2:5000-5950" in msg and "row 1" in msg
        assert "chr3" not in msg and "row 2" not in msg

    def test_guards_survive_python_O(self):
        import subprocess
        import sys
        import fragmentomics_tools
        root = os.path.dirname(os.path.dirname(fragmentomics_tools.__file__))
        script = (
            "import pandas as pd\n"
            "from fragmentomics_tools.dataframe import RegionDataFrame\n"
            "def r(stop): return RegionDataFrame(pd.DataFrame("
            "{'contig':['chr1'],'start':[1000],'stop':[stop]}), ref='hg38')\n"
            "assert not __debug__\n"
            "for stop, w, s in [(2000, 300, 200), (1950, 200, 100), (1300, 400, 100)]:\n"
            "    try:\n"
            "        r(stop).bin_regions_into_windows(w, stride=s)\n"
            "    except ValueError as e:\n"
            "        print(str(e).splitlines()[0])\n"
        )
        env = dict(os.environ, PYTHONPATH=root)
        out = subprocess.run([sys.executable, "-O", "-c", script], cwd=root,
                             capture_output=True, text=True, env=env, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        # Each case must be refused by ITS guard, not by some later error.
        lines = out.stdout.splitlines()
        assert len(lines) == 3, out.stdout
        for line, want in zip(lines, ["evenly divisible", "not a multiple of stride",
                                      "shorter than window_size"]):
            assert want in line, line


def _make_srdf_with_fragments(start=1000, stop=2000):
    """Build a synthetic SRDF with a real RegionFragmentArray attached."""
    region = Region("chr1", start, stop, ref="hg38")
    length = stop - start
    frag_starts = np.array([100, 200, 300, 400, 500])
    frag_stops = np.array([250, 350, 450, 550, 650])
    rfa = RegionFragmentArray(frag_starts, frag_stops, region, max_frag_len=511)

    srdf = SampleAndRegionDataFrame(
        pd.DataFrame({
            "contig": ["chr1"],
            "start": [start],
            "stop": [stop],
            "sample_id": ["s1"],
            "frag_h5": ["/data/s1.h5"],
        }),
        ref="hg38",
    )
    srdf["fragment_array"] = [rfa]
    return srdf


def test_srdf_bin_overlapping_windows_subsets_arrays():
    """With mode gone, SRDF binning needs no refusal: every window lies in
    its parent, so each array is subset to its own window."""
    srdf = _make_srdf_with_fragments()
    result = srdf.bin_regions_into_windows(400, stride=200)
    assert len(result) == 4
    for row in result.itertuples():
        fa = row.fragment_array
        assert (fa.region.start, fa.region.stop) == (row.start, row.stop)
        assert 1000 <= row.start and row.stop <= 2000


def test_srdf_bin_overlapping_windows_fragment_content():
    """Each window's fragments equal an independent filter over the parent's
    raw arrays (not subset_by_region, the code under test). The library rule
    (``valid_idxs``) has THREE branches, not two: it keeps a fragment whose
    start lies in [lo, hi), or whose stop lies in (lo, hi], **or which
    straddles the window entirely** (start < lo and stop > hi). Fragments are
    never clipped, and this is not strict containment.

    The straddle branch is easy to omit from an oracle, and an oracle without
    it still passes on any dataset whose fragments are all shorter than the
    window -- which is why ``151-651`` is here: at 500 bp it is longer than
    the 400 bp window and straddles [200, 600), so exactly one window
    exercises that branch. Do not shorten it.
    """
    start, stop = 1000, 2000
    raw_starts = np.array([0, 100, 150, 151, 199, 200, 390, 500, 610, 700, 845])
    raw_stops = np.array([150, 250, 400, 651, 401, 400, 600, 650, 790, 1000, 1000])
    raw_w = np.linspace(0.5, 5.0, len(raw_starts))
    rfa = RegionFragmentArray(raw_starts, raw_stops,
                              Region("chr1", start, stop, ref="hg38"),
                              weights=raw_w, max_frag_len=511)
    srdf = _make_srdf_with_fragments(start, stop)
    srdf["fragment_array"] = [rfa]
    result = srdf.bin_regions_into_windows(400, stride=200)
    assert len(result) == 4
    for row in result.itertuples():
        lo, hi = row.start - start, row.stop - start
        keep = (((raw_starts >= lo) & (raw_starts < hi))
                | ((raw_stops > lo) & (raw_stops <= hi))
                | ((raw_starts < lo) & (raw_stops > hi)))
        fa = row.fragment_array
        order = np.lexsort((fa.stops_0, fa.starts_0))
        np.testing.assert_array_equal(fa.starts_0[order], raw_starts[keep] - lo)
        np.testing.assert_array_equal(fa.stops_0[order], raw_stops[keep] - lo)
        np.testing.assert_allclose(fa.weights[order], raw_w[keep])


class TestSRDFTruncateRegionsCoupling:
    """truncate_regions on an SRDF must resize attached fragment arrays.

    The layer-2 annotation hook in ``geometry`` is the mechanism, so the
    method and the free function take the same path.
    """

    def test_fragment_array_follows_truncation(self):
        srdf = _make_srdf_with_fragments()
        result = srdf.truncate_regions(left_amt=200, right_amt=300)
        fa = result.iloc[0].fragment_array
        expected_length = 500  # 1000 - 200 - 300
        assert result.iloc[0].start == 1200
        assert result.iloc[0].stop == 1700
        assert fa.length == expected_length
        assert fa.region.start == 1200
        assert fa.region.stop == 1700

    def test_fragment_array_follows_truncation_left_only(self):
        srdf = _make_srdf_with_fragments()
        result = srdf.truncate_regions(left_amt=300)
        fa = result.iloc[0].fragment_array
        assert fa.length == 700
        assert fa.region.start == 1300
        assert fa.region.stop == 2000

    def test_fragment_array_follows_truncation_right_only(self):
        srdf = _make_srdf_with_fragments()
        result = srdf.truncate_regions(right_amt=400)
        fa = result.iloc[0].fragment_array
        assert fa.length == 600
        assert fa.region.start == 1000
        assert fa.region.stop == 1600


# ── shared mixed-strand multi-row fixture ─────────────────────────────
#
# Single-row frames cannot reach the cases the row-wise geometry guards
# exist for (a per-frame strand, a positional-vs-label mismatch). This
# frame mixes every strand with even and odd lengths, on a non-default,
# non-monotonic index. Row-wise geometry tests use it as their default.

MIXED_STARTS = [1000, 5000, 9000, 13000, 17000, 21000]
MIXED_LENGTHS = [100, 200, 150, 101, 201, 301]  # minus rows: 200, 101, 301
MIXED_STRANDS = ["+", "-", ".", "-", "+", "-"]
MIXED_INDEX = [7, 3, 11, 0, 5, 2]


def mixed_rdf(ref="hg38", contig="chr1", offset=0):
    """``offset`` shifts every row; ``ref``/``contig`` place the frame."""
    starts = [offset + s for s in MIXED_STARTS]
    return RegionDataFrame(
        pd.DataFrame(
            {"contig": [contig] * 6, "start": starts,
             "stop": [s + n for s, n in zip(starts, MIXED_LENGTHS)],
             "strand": MIXED_STRANDS},
            index=MIXED_INDEX,
        ),
        ref=ref,
    )


def mixed_srdf_with_arrays(ref="hg38", contig="chr1", offset=0):
    rdf = mixed_rdf(ref, contig, offset)
    srdf = SampleAndRegionDataFrame(
        pd.DataFrame(rdf).assign(sample_id="s"), ref=ref
    )
    # Per-row fragment sets differ (row i gets i extra bp of spread) so a
    # row swap cannot pass a byte comparison.
    srdf["fragment_array"] = [
        RegionFragmentArray(
            np.array([10, 20, 30 + i]), np.array([60, 80, 95 + i]),
            Region(contig, a, a + n, s, ref=ref), max_frag_len=511,
            weights=np.array([0.5, 1.25, 2.0 + i]),
        )
        for i, (a, n, s) in enumerate(
            zip(rdf.start, MIXED_LENGTHS, MIXED_STRANDS)
        )
    ]
    assert srdf.has_fragment_array
    return srdf


def _oriented_index(start, stop, strand, pos):
    return stop - 1 - pos if strand == "-" else pos - start


class TestMixedFrameCenterOnSummit:
    """F2: center_on_summit reads each row's own strand."""

    @pytest.mark.parametrize("offset_branch", [False, True])
    def test_every_row_puts_summit_at_oriented_half(self, offset_branch):
        rdf = mixed_rdf()
        # A summit off-centre in every row, so a centring move is required.
        summits = np.array(MIXED_STARTS) + np.array(MIXED_LENGTHS) // 3
        rdf["summit"] = summits - (np.array(MIXED_STARTS) if offset_branch else 0)
        out = rdf.center_on_summit()
        assert list(out.index) == MIXED_INDEX
        for i, (st, sp, s) in enumerate(zip(out.start, out.stop, out.strand)):
            assert sp - st == MIXED_LENGTHS[i]
            assert _oriented_index(st, sp, s, summits[i]) == MIXED_LENGTHS[i] // 2, i


class TestMixedFrameResizeValidation:
    def test_srdf_with_arrays_misaligned_series_names_alignment(self):
        """F1: the alignment check runs before the positional widening check.

        By label every row shrinks; by position row 0 gets 291 > 100 bp,
        so a widening check reached first would answer with the wrong error.
        """
        srdf = mixed_srdf_with_arrays()
        by_label = pd.Series(np.array(MIXED_LENGTHS) - 10, index=srdf.index)
        sizes = by_label.iloc[::-1]
        assert (sizes.to_numpy() > np.array(MIXED_LENGTHS)).any()
        assert (sizes.reindex(srdf.index) <= srdf.region_lengths).all()
        with pytest.raises(ValueError) as exc:
            srdf.resize_regions(sizes)
        msg = str(exc.value)
        assert ".to_numpy()" in msg and ".reindex(rdf.index)" in msg
        assert not isinstance(exc.value, AnnotationCannotFollowError)

    @pytest.mark.parametrize("bad", [0, -5])
    def test_nonpositive_new_size_raises_naming_first_bad_row(self, bad):
        """F3: a size < 1 raises, naming the first bad row (here row 3)."""
        rdf = mixed_rdf()
        sizes = np.array(MIXED_LENGTHS) - 10
        sizes[3] = bad
        sizes[5] = bad
        with pytest.raises(ValueError, match=r"row 3 \(chr1:13000-13101\)"):
            rdf.resize_regions(sizes)

    def test_nonpositive_scalar_raises(self):
        with pytest.raises(ValueError, match="new_size must be >= 1"):
            mixed_rdf().resize_regions(0)

    def test_nonpositive_raises_on_srdf_with_arrays(self):
        with pytest.raises(ValueError, match="new_size must be >= 1"):
            mixed_srdf_with_arrays().resize_regions(
                [50, 50, 50, 0, 50, 50]
            )

    @pytest.mark.parametrize("cls", ["rdf", "srdf"])
    @pytest.mark.parametrize("sizes", [[50], [50, 60], np.array([50] * 7)])
    def test_wrong_length_sequence_raises(self, cls, sizes):
        """F7: a non-scalar needs exactly one entry per row."""
        frame = mixed_rdf() if cls == "rdf" else mixed_srdf_with_arrays()
        with pytest.raises(ValueError, match="one size per row"):
            frame.resize_regions(sizes)

    def test_scalar_still_broadcasts(self):
        """Pins unchanged behaviour: passes before and after."""
        out = mixed_rdf().resize_regions(50)
        assert list(out.stop - out.start) == [50] * 6
        assert list(out.index) == MIXED_INDEX


class TestNegativeAmountsRaiseValueError:
    def test_expand_regions(self):
        with pytest.raises(ValueError, match="non-negative"):
            mixed_rdf().expand_regions(left_amt=-1)

    def test_truncate_regions(self):
        with pytest.raises(ValueError, match="non-negative"):
            mixed_rdf().truncate_regions(right_amt=-1)

    def test_region_truncate(self):
        with pytest.raises(ValueError, match="non-negative"):
            Region("chr1", 1000, 1100).truncate(left_amt=-1)

    def test_fragment_array_truncate(self):
        fa = mixed_srdf_with_arrays().fragment_array.iloc[0]
        with pytest.raises(ValueError, match="non-negative"):
            fa.truncate(right_amt=-1)


class TestStrandAwareMidpoint:
    """Region.midpoint is the base at oriented 5'->3' index L//2 (owner
    ruling 2026-12-03); the fragment-array forwards follow it."""

    @staticmethod
    def _expected(start, stop, strand):
        n = stop - start
        return stop - 1 - n // 2 if strand == "-" else start + n // 2

    def test_every_row_and_every_forward(self):
        srdf = mixed_srdf_with_arrays()
        for (st, sp, s, rfa) in zip(
            srdf.start, srdf.stop, srdf.strand, srdf.fragment_array
        ):
            want = self._expected(st, sp, s)
            assert rfa.region.midpoint == want, (st, sp, s)
            assert rfa.midpoint == want
            assert rfa.midpoint_0 == want - st
            assert rfa.fragment_matrix.midpoint == want
            assert _oriented_index(st, sp, s, want) == (sp - st) // 2

    def test_minus_even_is_one_lower(self):
        assert Region("chr1", 1000, 1100, "-").midpoint == 1049
        assert Region("chr1", 1000, 1101, "-").midpoint == 1050

    @pytest.mark.parametrize("strand", ["+", ".", None])
    @pytest.mark.parametrize("stop", [1100, 1101])
    def test_plus_and_strandless_unchanged(self, strand, stop):
        """Pins unchanged behaviour: passes before and after."""
        assert Region("chr1", 1000, stop, strand).midpoint == 1000 + (stop - 1000) // 2

    @staticmethod
    def _one_base_at_d14_site(start, stop, strand):
        """A 1 bp fragment on the D14 site of the ORIGINAL region: oriented
        5'->3' index L//2, i.e. genomic start + L//2 on + and strandless,
        stop - 1 - L//2 on -. Computed here from (start, stop, strand), never
        from any array's region label."""
        n = stop - start
        i = (n - 1 - n // 2) if strand == "-" else n // 2
        return RegionFragmentArray(np.array([i]), np.array([i + 1]),
                                   Region("chr1", start, stop, strand),
                                   max_frag_len=511)

    @pytest.mark.parametrize("stop", [1100, 1101], ids=["evenL", "oddL"])
    @pytest.mark.parametrize("orient,strand", [
        ("none", "+"), ("none", "-"), ("none", "."),
        # make_data_direction_match_strand raises TypeError on strandless.
        ("match_strand", "+"), ("match_strand", "-"),
        ("reverse_strand", "+"), ("reverse_strand", "-"), ("reverse_strand", "."),
    ])
    def test_midpoint_0_is_data_order_index_of_d14_site(self, orient, strand, stop):
        """F1: midpoint_0 is the data-order index of the D14 site, on
        unflipped, flipped strandless and flipped stranded (odd and even L)
        arrays. The expectation is the fragment's own data position."""
        n = stop - 1000
        arr = self._one_base_at_d14_site(1000, stop, strand)
        if orient == "match_strand":
            arr = arr.make_data_direction_match_strand()
            assert arr.is_flipped is (strand == "-")
        elif orient == "reverse_strand":
            arr = arr.reverse_strand()
            assert arr.is_flipped
        # Read the position from the data, as starts_0 and as the pileup.
        assert arr.dense_array.sum(axis=0).nonzero()[0].tolist() == [arr.starts_0[0]]
        assert arr.midpoint_0 == arr.starts_0[0], (orient, strand, stop)
        if orient == "match_strand" and strand == "-":
            assert arr.midpoint_0 == n // 2

    def test_midpoint_equals_summit_after_centering(self):
        rdf = mixed_rdf()
        summits = np.array(MIXED_STARTS) + np.array(MIXED_LENGTHS) // 3
        rdf["summit"] = summits
        out = rdf.center_on_summit()
        for i, (st, sp, s) in enumerate(zip(out.start, out.stop, out.strand)):
            assert Region("chr1", st, sp, s).midpoint == summits[i], i


# ── hg19 contig ends: where hg19 is longer than hg38 ──────────────────
#
# hg19 chr1 is 249,250,621 bp and hg38 chr1 is 248,956,422. Every row of
# the tail frame lies in that gap, and the last one ends exactly at the
# hg19 contig end. `Region.intersect` once built its result without `ref`,
# so it defaulted to hg38 and every fragment-array subset there raised.

HG19_CHR1_LEN = 249_250_621
HG19_CHRX_LEN = 155_270_560  # hg38 chrX is LONGER, so the mirror case
_MIXED_SPAN = MIXED_STARTS[-1] + MIXED_LENGTHS[-1]
TAIL_OFFSET = HG19_CHR1_LEN - _MIXED_SPAN
UPSTREAM_SHIFT = 100_000_000


def _srdf_digest(srdf, shift):
    """Byte digest of every row, coordinates rebased by ``shift``.

    Field bytes, NOT `RegionFragmentArray.__eq__`: that sorts and uses
    allclose, so it would accept a reordered or perturbed array.
    """
    import hashlib

    out = []
    for idx, row in srdf.iterrows():
        h = hashlib.sha256()
        h.update(repr((idx, row.contig, int(row.start) - shift,
                       int(row.stop) - shift, row.strand)).encode())
        fa = row.fragment_array
        for arr in (fa.starts_0, fa.stops_0, fa.weights):
            a = np.ascontiguousarray(arr)
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
        h.update(repr((fa.region.start - shift, fa.region.stop - shift,
                       fa.region.strand, fa.region.ref, fa.length,
                       fa.is_flipped)).encode())
        out.append(h.hexdigest())
    return out


def _with_summit(srdf):
    srdf = srdf.copy()
    srdf["summit"] = srdf.start + 7
    return srdf


def _with_centred_summit(frame):
    """Summit already on each row's D14 site, so centring moves nothing and
    stays inside the row's span (a contained move on an SRDF with arrays)."""
    frame = frame.copy()
    frame["summit"] = [r.midpoint for r in frame.iter_regions()]
    return frame


def _free(name, *args, **kwargs):
    """The layer-2 free function, for `transform(frame)` tables."""
    from fragmentomics_tools import geometry
    return lambda f: getattr(geometry, name)(f, *args, **kwargs)


# (id, transform). Every transform keeps each row inside its span, so all of
# them run with fragment arrays attached. Methods and free functions take
# the same layer-2 path; one free function is kept for coverage.
SRDF_GEOMETRY_TRANSFORMS = [
    ("resize_regions", lambda f: f.resize_regions(90)),
    ("truncate_regions", lambda f: f.truncate_regions(left_amt=3, right_amt=4)),
    ("bin_regions_into_windows",
     lambda f: f.bin_regions_into_windows(50, stride=1)),
    ("center_on_summit", lambda f: _with_centred_summit(f).center_on_summit()),
    ("expand_regions_zero", lambda f: f.expand_regions(0, 0)),
    ("free_resize_regions", _free("resize_regions", 90)),
]


class TestHg19ContigEnd:
    def test_tail_frame_is_past_hg38_end_and_touches_hg19_end(self):
        srdf = mixed_srdf_with_arrays("hg19", "chr1", TAIL_OFFSET)
        assert srdf.start.min() > 248_956_422
        assert srdf.stop.max() == HG19_CHR1_LEN

    @pytest.mark.parametrize(
        "transform", [t for _, t in SRDF_GEOMETRY_TRANSFORMS],
        ids=[n for n, _ in SRDF_GEOMETRY_TRANSFORMS],
    )
    def test_tail_bytes_equal_upstream_bytes(self, transform):
        tail = transform(mixed_srdf_with_arrays("hg19", "chr1", TAIL_OFFSET))
        up = transform(mixed_srdf_with_arrays(
            "hg19", "chr1", TAIL_OFFSET - UPSTREAM_SHIFT))
        assert len(tail) == len(up) > 0
        assert _srdf_digest(tail, TAIL_OFFSET) == _srdf_digest(
            up, TAIL_OFFSET - UPSTREAM_SHIFT)

    def test_row_past_hg19_chrx_end_is_refused(self):
        # Valid under hg38 (chrX 156,040,895 bp), invalid under hg19.
        with pytest.raises(ValueError, match="chrX length"):
            mixed_srdf_with_arrays("hg19", "chrX", HG19_CHRX_LEN - _MIXED_SPAN + 1)
        rdf = mixed_rdf("hg19", "chrX", HG19_CHRX_LEN - _MIXED_SPAN)
        with pytest.raises(ValueError, match="155270560"):
            rdf.expand_regions(left_amt=0, right_amt=1)


class TestDiscardUsesFrameContigLengths:
    """`discard_invalid_resizes` reads the frame's own ref's contig lengths."""

    @staticmethod
    def _one(contig, start, stop, ref):
        return RegionDataFrame(
            pd.DataFrame({"contig": [contig], "start": [start], "stop": [stop]},
                         index=[4]),
            ref=ref,
        )

    def test_chr1_tail_kept_under_hg19(self):
        # Past the hg38 chr1 end, inside hg19's.
        rdf = self._one("chr1", 249_000_000, 249_000_100, "hg19")
        out = rdf.resize_regions(200, discard_invalid_resizes=True)
        assert list(out.index) == [4]
        assert out.ref == "hg19"

    def test_chrx_tail_dropped_under_hg19(self):
        # Grows past the hg19 chrX end, still inside hg38's.
        rdf = self._one("chrX", HG19_CHRX_LEN - 100, HG19_CHRX_LEN, "hg19")
        out = rdf.resize_regions(400, discard_invalid_resizes=True)
        assert len(out) == 0
        hg38 = self._one("chrX", HG19_CHRX_LEN - 100, HG19_CHRX_LEN, "hg38")
        assert len(hg38.resize_regions(400, discard_invalid_resizes=True)) == 1


# ── ref preservation: only lift_over may change a ref ─────────────────
#
# Owner rule (2026-12-04): operations between different refs are not
# allowed, and only lift_over changes the ref. Every geometry op below must
# hand back the input's ref on the frame AND on every fragment array. Add a
# new geometry op here; one that drops the ref then fails.

REF_OFFSET = 10_000_000  # hg19 chr1 is liftable to hg38 here

# (id, frame kind, transform). "srdf" frames carry fragment arrays.
REF_PRESERVING_OPS = [
    ("rdf_resize", "rdf", lambda f: f.resize_regions(90)),
    ("rdf_resize_per_row", "rdf",
     lambda f: f.resize_regions([m - 1 for m in MIXED_LENGTHS])),
    ("rdf_resize_discard", "rdf",
     lambda f: f.resize_regions(90, discard_invalid_resizes=True)),
    ("rdf_expand", "rdf", lambda f: f.expand_regions(left_amt=5, right_amt=7)),
    ("rdf_expand_strand_aware", "rdf",
     lambda f: f.expand_regions(left_amt=5, right_amt=7, strand_aware=True)),
    ("rdf_truncate", "rdf", lambda f: f.truncate_regions(left_amt=3, right_amt=4)),
    ("rdf_truncate_strand_aware", "rdf",
     lambda f: f.truncate_regions(left_amt=3, right_amt=4, strand_aware=True)),
    ("rdf_bin", "rdf", lambda f: f.bin_regions_into_windows(50, stride=1)),
    ("rdf_center_on_summit", "rdf", lambda f: _with_summit(f).center_on_summit()),
    ("rdf_sort", "rdf", lambda f: f.sort()),
    ("rdf_unique_regions", "rdf", lambda f: f.unique_regions()),
    ("srdf_no_arrays_expand", "srdf_bare",
     lambda f: f.expand_regions(left_amt=5, right_amt=7)),
    ("srdf_resize", "srdf", lambda f: f.resize_regions(90)),
    ("srdf_resize_discard", "srdf",
     lambda f: f.resize_regions(90, discard_invalid_resizes=True)),
    ("srdf_truncate", "srdf", lambda f: f.truncate_regions(left_amt=3, right_amt=4)),
    ("srdf_truncate_strand_aware", "srdf",
     lambda f: f.truncate_regions(left_amt=3, right_amt=4, strand_aware=True)),
    ("srdf_bin", "srdf", lambda f: f.bin_regions_into_windows(50, stride=1)),
    ("srdf_center_on_summit", "srdf",
     lambda f: _with_centred_summit(f).center_on_summit()),
    ("srdf_expand_zero", "srdf", lambda f: f.expand_regions(0, 0)),
    ("srdf_resize_boundaries_shrink", "srdf",
     lambda f: f._resize_region_boundaries(left=2, right=-3)),
    ("srdf_free_truncate", "srdf", _free("truncate_regions", 3, 4)),
    ("srdf_free_bin", "srdf", _free("bin_regions_into_windows", 50, stride=1)),
    ("rdf_tf_motif", "rdf_uniform", lambda f: _motif(f, [(5, "+")] * 6)),
    ("srdf_tf_motif", "srdf_uniform",
     lambda f: _motif(f, [(5, s) for s in _uniform_strands(f)])),
]


def _ref_frame(kind, ref="hg19"):
    if kind == "rdf":
        return mixed_rdf(ref, "chr1", REF_OFFSET)
    if kind == "rdf_uniform":
        return mixed_rdf(ref, "chr1", REF_OFFSET).resize_regions(100)
    srdf = mixed_srdf_with_arrays(ref, "chr1", REF_OFFSET)
    if kind == "srdf_uniform":
        return srdf.resize_regions(100)
    return srdf.drop(columns="fragment_array") if kind == "srdf_bare" else srdf


class TestGeometryOpsKeepRef:
    @pytest.mark.parametrize(
        "kind,transform", [(k, t) for _, k, t in REF_PRESERVING_OPS],
        ids=[n for n, _, _ in REF_PRESERVING_OPS],
    )
    def test_output_ref_equals_input_ref(self, kind, transform, monkeypatch):
        _install_fake_motif_scanner(monkeypatch)
        frame = _ref_frame(kind)
        assert frame.ref == "hg19"
        out = transform(frame)
        assert len(out) > 0
        assert out.ref == "hg19"
        if "fragment_array" in out.columns:
            assert [fa.region.ref for fa in out.fragment_array] == ["hg19"] * len(out)
            assert [r.ref for r in out.iter_regions()] == ["hg19"] * len(out)

    def test_lift_over_changes_ref(self):
        """The one sanctioned ref change: lift_over DOES move the ref."""
        out = mixed_rdf("hg19", "chr1", REF_OFFSET).lift_over("hg38")
        assert len(out) > 0
        assert out.ref == "hg38"
        assert [r.ref for r in out.iter_regions()] == ["hg38"] * len(out)


# ── center_regions_on_tf_motif without JASPAR, torch weights or a fasta ──
#
# The method imports `TFConv1D` and `SeqDataSet` from `motif` at call time;
# these fakes stand in for them so a test chooses each row's motif offset and
# strand. Only the scan is faked: the re-centring and the layer-2 path that
# follows it are the production code.

_MOTIF_PLAN = []  # [(offset, strand), ...] per row, set by `_motif`


class _FakeSeqDataSet:
    def __init__(self, region_dataframe, ref_path):
        self.region_dataframe = region_dataframe
        self.width = int((region_dataframe.stop - region_dataframe.start).iloc[0])

    def __len__(self):
        return len(self.region_dataframe)

    def __getitem__(self, i):
        import torch
        offset, strand = _MOTIF_PLAN[i]
        return torch.tensor([offset, 1 if strand == "-" else 0, self.width])


class _FakeTFConv1D:
    def __init__(self, tf_width, **kwargs):
        import torch
        self.tf_width = tf_width
        self.kernel_f = torch.zeros(1)

    def eval(self):
        return self

    def __call__(self, seqs):
        # (batch, channel, strand, position); the scan's max picks the plan.
        import torch
        n_pos = int(seqs[0, 2]) - self.tf_width + 1
        out = torch.zeros(len(seqs), 1, 2, n_pos)
        for b, (offset, minus, _) in enumerate(seqs.tolist()):
            out[b, 0, minus, offset] = 1.0
        return out


def _install_fake_motif_scanner(monkeypatch):
    from fragmentomics_tools import motif
    monkeypatch.setattr(motif, "TFConv1D", _FakeTFConv1D)
    monkeypatch.setattr(motif, "SeqDataSet", _FakeSeqDataSet)


def _motif(frame, plan, **kwargs):
    """`center_regions_on_tf_motif` with the faked scan placing row i's
    15 bp motif at ``plan[i] = (offset, strand)`` in its search window."""
    _MOTIF_PLAN[:] = plan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # short-region advisory
        return frame.center_regions_on_tf_motif(
            ["FAKE"], target_len=15, num_workers=0, ref_path="unused",
            quiet=True, **kwargs,
        )


def _uniform_strands(frame):
    """A motif strand per row that its array accepts: the row's own strand,
    "+" for strandless rows."""
    return ["-" if s == "-" else "+" for s in frame.strand]


# ── 4a-ii: positional annotations follow every geometry entry point ───
#
# Owner contract (2026-12-01, 2026-12-04): seven entry points run one
# layer-2 path -- snapshot, compute, discover, containment check, refuse,
# hook. A row that stays inside its input row's span carries its fragment
# array along (subset onto the new region, built WITH strand and ref); any
# row that leaves it raises AnnotationCannotFollowError before an array is
# touched. All tests use the mixed fixture: +/-/., even/odd, index
# [7, 3, 11, 0, 5, 2].

from fragmentomics_tools.annotation import AnnotationCannotFollowError  # noqa: E402


def _expected_arrays(before, out):
    """Each output row's array, computed independently of layer 2: the
    PARENT's array (looked up by index label) subset onto the output row's
    region with its strand and ref."""
    parents = dict(zip(before.index, before["fragment_array"]))
    return [
        parents[idx].subset_by_region(
            Region(r.contig, r.start, r.stop,
                   None if r.strand == "." else r.strand, ref=before.ref))
        for idx, r in zip(out.index, out.itertuples())
    ]


def _assert_arrays_follow(before, out):
    assert len(out) > 0
    want = _expected_arrays(before, out)
    for i, (got, exp, r) in enumerate(zip(out["fragment_array"], want,
                                          out.itertuples())):
        assert (got.region.start, got.region.stop) == (r.start, r.stop), i
        assert got.region.ref == before.ref
        assert got.region.strand == exp.region.strand, i
        np.testing.assert_array_equal(got.starts_0, exp.starts_0)
        np.testing.assert_array_equal(got.stops_0, exp.stops_0)
        np.testing.assert_array_equal(got.weights, exp.weights)


def _assert_untouched(frame, coords, arrays):
    pd.testing.assert_frame_equal(
        pd.DataFrame(frame[["contig", "start", "stop", "strand"]]), coords)
    assert all(a is b for a, b in zip(frame["fragment_array"], arrays))


def _shrink_sizes():
    return [n - 1 - (i % 2) for i, n in enumerate(MIXED_LENGTHS)]


def _widen_row_3(lengths):
    sizes = list(lengths)
    sizes[3] += 2
    return sizes


# (id, contained transform, out-of-span transform or None). None marks an
# entry point that cannot leave the span by construction (truncation only
# shrinks; windows tile inside their parent).
ENTRY_POINTS = [
    ("expand_regions",
     lambda f: f.expand_regions(0, 0),
     lambda f: f.expand_regions(0, 1)),
    ("resize_regions",
     lambda f: f.resize_regions(_shrink_sizes()),
     lambda f: f.resize_regions(_widen_row_3(MIXED_LENGTHS))),
    ("_resize_region_boundaries",
     lambda f: f._resize_region_boundaries(left=4, right=-5, strand_aware=True),
     lambda f: f._resize_region_boundaries(left=-1)),
    ("bin_regions_into_windows",
     lambda f: f.bin_regions_into_windows(25, stride=1),
     None),
    ("truncate_regions",
     lambda f: f.truncate_regions(7, 2, strand_aware=True),
     None),
    ("center_on_summit",
     lambda f: _with_centred_summit(f).center_on_summit(),
     lambda f: _with_summit(f).center_on_summit()),
]


class TestEveryEntryPointCarriesArrays:
    @pytest.mark.parametrize("contained", [e[1] for e in ENTRY_POINTS],
                             ids=[e[0] for e in ENTRY_POINTS])
    def test_contained_move_follows(self, contained):
        srdf = mixed_srdf_with_arrays()
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        out = contained(srdf)
        _assert_arrays_follow(srdf, out)
        _assert_untouched(srdf, coords, arrays)

    REFUSABLE = [e for e in ENTRY_POINTS if e[2] is not None]

    @pytest.mark.parametrize("leaves", [e[2] for e in REFUSABLE],
                             ids=[e[0] for e in REFUSABLE])
    def test_out_of_span_move_refused_before_any_change(self, leaves):
        srdf = mixed_srdf_with_arrays()
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        with pytest.raises(AnnotationCannotFollowError) as e:
            leaves(srdf)
        msg = str(e.value)
        assert "'fragment_array'" in msg and "re-attach" in msg
        assert e.value.column == "fragment_array"
        _assert_untouched(srdf, coords, arrays)

    def test_error_names_method_and_first_offending_row(self):
        srdf = mixed_srdf_with_arrays()
        sizes = _widen_row_3(MIXED_LENGTHS)
        sizes[5] += 2
        with pytest.raises(AnnotationCannotFollowError) as e:
            srdf.resize_regions(sizes)
        assert e.value.method == "resize_regions"
        # Rows 3 (index 0, chr1:13000-13101, minus) and 5 (index 2,
        # chr1:21000-21301, minus) both widen by 2, 1 bp on each side; row 3
        # comes first and becomes 12999-13102.
        msg = str(e.value)
        assert "output row 3 (index 0)" in msg
        assert "12999-13102" in msg and "13000-13101" in msg
        assert "index 2" not in msg and "21000-21301" not in msg

    def test_free_functions_take_the_same_path(self):
        from fragmentomics_tools import geometry
        srdf = mixed_srdf_with_arrays()
        out = geometry.truncate_regions(srdf, 7, 2, strand_aware=True)
        _assert_arrays_follow(srdf, out)
        with pytest.raises(AnnotationCannotFollowError):
            geometry.expand_regions(srdf, 0, 1)

    def test_discard_drops_a_row_and_keeps_alignment(self):
        # Row 0 (index 7) starts 50 bp from chr1's start, inside the 60 bp
        # buffer, so it alone is discarded; every survivor shifts up one
        # position and must still get its own parent's array.
        srdf = mixed_srdf_with_arrays(offset=-950)
        out = srdf.resize_regions(
            [n - 2 for n in MIXED_LENGTHS], discard_invalid_resizes=True,
            discard_buffer_bp=60,
        )
        assert list(out.index) == [3, 11, 0, 5, 2]
        _assert_arrays_follow(srdf, out)

    def test_discard_near_contig_end_drops_a_middle_row(self):
        # hg38 chr1 is 248,956,422 bp. Row 5 (index 2, chr1 offset+21000,
        # 301 bp) ends 10 bp before the contig end; shrinking by 2 keeps its
        # stop within 60 bp of the end, so it alone is discarded. It is moved
        # to position 2 so that later rows shift up past the dropped one.
        chr1 = 248_956_422
        srdf = mixed_srdf_with_arrays(offset=chr1 - 21_301 - 10)
        srdf = srdf.iloc[[0, 1, 5, 2, 3, 4]]
        assert list(srdf.index) == [7, 3, 2, 11, 0, 5]
        lengths = [MIXED_LENGTHS[i] for i in [0, 1, 5, 2, 3, 4]]
        out = srdf.resize_regions(
            [n - 2 for n in lengths], discard_invalid_resizes=True,
            discard_buffer_bp=60,
        )
        assert list(out.index) == [7, 3, 11, 0, 5]
        _assert_arrays_follow(srdf, out)

    def test_duplicated_input_index_uses_parent_position(self):
        """F5: bin then truncate. The truncate input repeats each index label
        once per window, so the parent must be found by position. Expected
        arrays are built positionally from the binned frame."""
        srdf = mixed_srdf_with_arrays()
        binned = srdf.bin_regions_into_windows(25, stride=1)
        assert binned.index.duplicated().any()
        out = binned.truncate_regions(2, 3)
        assert len(out) == len(binned)
        assert list(out.index) == list(binned.index)
        # Truncation by (2, 3) moves each window's start right 2, stop left 3.
        assert list(out.start) == [s + 2 for s in binned.start]
        assert list(out.stop) == [s - 3 for s in binned.stop]
        for j, (parent, got, r) in enumerate(zip(
                binned["fragment_array"], out["fragment_array"], out.itertuples())):
            exp = parent.subset_by_region(Region(
                r.contig, r.start, r.stop,
                None if r.strand == "." else r.strand, ref=srdf.ref))
            assert (got.region.start, got.region.stop) == (r.start, r.stop), j
            np.testing.assert_array_equal(got.starts_0, exp.starts_0)
            np.testing.assert_array_equal(got.stops_0, exp.stops_0)
            np.testing.assert_array_equal(got.weights, exp.weights)

    @pytest.mark.parametrize("move", [
        lambda f: f.expand_regions(0, 0),
        lambda f: _with_centred_summit(f).center_on_summit(),
        "motif",
    ], ids=["expand_regions", "center_on_summit", "center_regions_on_tf_motif"])
    def test_oriented_arrays_are_refused(self, move, monkeypatch):
        """F6: a contained move on flipped arrays reaches subset_by_region,
        which refuses them; the caller's frame is left untouched."""
        srdf = mixed_srdf_with_arrays()
        if move == "motif":
            _install_fake_motif_scanner(monkeypatch)
            srdf = srdf.resize_regions(100)
            plan = [(5, s) for s in _uniform_strands(srdf)]
            move = lambda f: _motif(f, plan)  # noqa: E731
        srdf["fragment_array"] = [a.reverse_strand() for a in srdf["fragment_array"]]
        assert all(a.is_flipped for a in srdf["fragment_array"])
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        with pytest.raises(ValueError, match="refuses an array with is_flipped=True"):
            move(srdf)
        _assert_untouched(srdf, coords, arrays)

    def test_bin_duplicates_parent_array_per_window(self):
        srdf = mixed_srdf_with_arrays()
        out = srdf.bin_regions_into_windows(25, stride=1)
        assert out.index.value_counts()[7] == 100 - 25 + 1
        _assert_arrays_follow(srdf, out)


class TestMotifRecentringThroughLayer2:
    """The seventh entry point. Re-centring rewrites start, stop AND strand."""

    @pytest.mark.parametrize("motif_strand", ["+", "-"])
    @pytest.mark.parametrize("length", [99, 100], ids=["oddL", "evenL"])
    def test_contained_recentre_follows_with_new_strand(self, length,
                                                        motif_strand,
                                                        monkeypatch):
        _install_fake_motif_scanner(monkeypatch)
        srdf = mixed_srdf_with_arrays().resize_regions(length)
        plan = [(i * 7, s) for i, s in enumerate(_uniform_strands(srdf))]
        plan[2] = (14, motif_strand)  # row 2 (index 11) is strandless
        out = _motif(srdf, plan)
        assert list(out.index) == MIXED_INDEX
        assert list(out.start - srdf.start) == [o for o, _ in plan]
        assert list(out.strand) == ["+", "-", motif_strand, "-", "+", "-"]
        if length == 100:
            # chr1:9000-9150 resized to 100 is 9025-9125; the 15 bp motif at
            # offset 14 is 9039-9054.
            assert (out.start.iloc[2], out.stop.iloc[2]) == (9039, 9054)
        arr = out["fragment_array"].iloc[2]
        assert arr.region.strand == motif_strand
        assert arr.is_flipped is False
        assert (arr.region.start, arr.region.stop) == (
            out.start.iloc[2], out.stop.iloc[2])
        _assert_arrays_follow(srdf, out)

    def test_recentre_out_of_span_is_refused(self, monkeypatch):
        _install_fake_motif_scanner(monkeypatch)
        srdf = mixed_srdf_with_arrays().resize_regions(100)
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        # A 140 bp search window starts 20 bp left of each row; offset 0
        # places the motif outside every row.
        plan = [(0, s) for s in _uniform_strands(srdf)]
        with pytest.raises(AnnotationCannotFollowError) as e:
            _motif(srdf, plan, tf_search_width=140)
        assert e.value.method == "center_regions_on_tf_motif"
        _assert_untouched(srdf, coords, arrays)

    @pytest.mark.parametrize("row, flipped", [(4, "-"), (1, "+")],
                             ids=["plus_to_minus", "minus_to_plus"])
    def test_strand_flip_is_refused_by_subset_by_region(self, row, flipped,
                                                        monkeypatch):
        """Coordinates stay inside the span, so containment passes; one
        stranded row's motif is on the other strand (row 4, index 5, is "+";
        row 1, index 3, is "-"). The hook must receive the new strand for
        `Region.intersect` to refuse the flip."""
        _install_fake_motif_scanner(monkeypatch)
        srdf = mixed_srdf_with_arrays().resize_regions(100)
        plan = [(5, s) for s in _uniform_strands(srdf)]
        assert plan[row][1] != flipped
        plan[row] = (5, flipped)
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        with pytest.raises(ValueError, match="ensure that strands match"):
            _motif(srdf, plan)
        _assert_untouched(srdf, coords, arrays)

    def test_strandless_arrays_take_motif_strand_and_orient(self, monkeypatch):
        """Strandless rows re-centred onto motifs take each motif's strand,
        with the data still in genomic order; orienting then mirrors the
        minus-motif arrays and leaves the plus-motif ones alone."""
        _install_fake_motif_scanner(monkeypatch)
        srdf = SampleAndRegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1"] * 4, "start": [1000, 2000, 3000, 4000],
                "stop": [1100, 2100, 3100, 4100], "strand": ["."] * 4,
                "sample_id": ["s"] * 4,
            }),
            ref="hg38",
        )
        # Fragments 1-10 bp and 3-12 bp into each motif window; the motif
        # sits at offset 20, so window-local starts are [1, 3], stops [11, 13].
        srdf["fragment_array"] = [
            RegionFragmentArray(
                np.array([21, 23]), np.array([31, 33]),
                Region("chr1", a, a + 100, ref="hg38"), max_frag_len=511,
                fragment_strands=np.array(["+", "+"]),
            )
            for a in srdf.start
        ]
        plan = [(20, "-"), (20, "+"), (20, "-"), (20, "+")]
        out = _motif(srdf, plan)
        assert list(out.strand) == ["-", "+", "-", "+"]
        for arr, (_, s), a in zip(out["fragment_array"], plan, srdf.start):
            assert arr.region.strand == s
            assert arr.is_flipped is False
            assert (arr.region.start, arr.region.stop) == (a + 20, a + 35)
            assert arr.starts_0.tolist() == [1, 3]
            assert arr.stops_0.tolist() == [11, 13]
        oriented = [a.make_data_direction_match_strand()
                    for a in out["fragment_array"]]
        for arr, (_, s) in zip(oriented, plan):
            if s == "-":
                # Mirrored in the 15 bp window: start' = 15 - stop, reversed.
                assert arr.is_flipped is True
                assert arr.starts_0.tolist() == [2, 4]
                assert arr.stops_0.tolist() == [12, 14]
                assert arr.fragment_strands.tolist() == ["-", "-"]
            else:
                assert arr.is_flipped is False
                assert arr.starts_0.tolist() == [1, 3]
                assert arr.fragment_strands.tolist() == ["+", "+"]

    def test_plain_rdf_still_recentres(self, monkeypatch):
        _install_fake_motif_scanner(monkeypatch)
        rdf = mixed_rdf().resize_regions(100)
        out = _motif(rdf, [(3, "-")] * 6, tf_search_width=140)
        assert list(out.start) == list(rdf.start - 20 + 3)
        assert list(out.strand) == ["-"] * 6


class _Track:
    """A minimal test-only positional annotation that is not a fragment
    array: records each region it is asked to follow."""
    can_widen = False

    def __init__(self, region, calls):
        self.region, self.calls = region, calls

    def on_resize(self, region):
        self.calls.append(region)
        return _Track(region, self.calls)


class _WideTrack(_Track):
    can_widen = True

    def on_resize(self, region):
        self.calls.append(region)
        return _WideTrack(region, self.calls)


def _rdf_with_track(cls=_Track, column="track"):
    rdf = mixed_rdf()
    calls = []
    rdf[column] = [cls(r, calls) for r in rdf.iter_regions()]
    return rdf, calls


class TestDiscoveryIsByProtocol:
    def test_non_fragment_annotation_is_discovered_and_follows(self):
        rdf, calls = _rdf_with_track()
        out = rdf.truncate_regions(3, 4, strand_aware=True)
        assert len(calls) == 6
        for t, r in zip(out["track"], out.iter_regions()):
            assert t.region == r and t.region.strand == r.strand
            assert t.region.ref == r.ref

    def test_non_fragment_annotation_refuses_widening_with_no_hook_call(self):
        """Refusal happens before ANY hook runs, not per row."""
        rdf, calls = _rdf_with_track()
        with pytest.raises(AnnotationCannotFollowError, match="'track'"):
            rdf.resize_regions(_widen_row_3(MIXED_LENGTHS))
        assert calls == []

    def test_can_widen_annotation_follows_a_widening(self):
        rdf, calls = _rdf_with_track(_WideTrack)
        out = rdf.expand_regions(5, 6)
        assert len(calls) == 6
        assert [(t.region.start, t.region.stop) for t in out["track"]] == list(
            zip(out.start, out.stop))

    def test_widenable_annotation_follows_center_on_summit(self):
        """A same-length move always leaves the span, so only an annotation
        that can widen observes the center_on_summit hook."""
        rdf, calls = _rdf_with_track(_WideTrack)
        moved = _with_summit(rdf)
        out = moved.center_on_summit()
        assert len(calls) == 6
        # Every row moves (the summit is 7 bp in, not at the centre) and
        # keeps its length.
        assert all(out.start.to_numpy() != rdf.start.to_numpy())
        assert list(out.stop - out.start) == MIXED_LENGTHS
        for t, r in zip(out["track"], out.iter_regions()):
            assert t.region == r
            assert t.region.strand == r.strand and t.region.ref == r.ref == "hg38"

    def test_on_resize_without_can_widen_is_an_error(self):
        """The protocol guard: something that looks like an annotation but
        fails the protocol would otherwise be silently left stale."""
        class Stale:
            def on_resize(self, region):
                return self

        rdf = mixed_rdf()
        rdf["stale"] = [Stale() for _ in range(len(rdf))]
        with pytest.raises(TypeError, match="'stale'.*PositionalAnnotation"):
            rdf.truncate_regions(1, 1)


class TestDiscoveryReadsEveryValue:
    """Discovery must look past row 0 and past None, and a column mixing
    annotation types refuses unless EVERY type can widen. These also guard
    the scalar-column fast path in `_positional_columns`."""

    def test_none_in_row_0_still_discovers_the_column(self):
        srdf = mixed_srdf_with_arrays()
        srdf["fragment_array"] = [None] + list(srdf["fragment_array"])[1:]
        out = srdf.truncate_regions(7, 2, strand_aware=True)
        assert out["fragment_array"].iloc[0] is None
        _assert_arrays_follow(srdf.iloc[1:], out.iloc[1:])

    def test_none_in_row_0_still_refuses_widening(self):
        srdf = mixed_srdf_with_arrays()
        srdf["fragment_array"] = [None] + list(srdf["fragment_array"])[1:]
        with pytest.raises(AnnotationCannotFollowError):
            srdf.resize_regions(_widen_row_3(MIXED_LENGTHS))

    def test_int_in_row_0_still_refuses_widening(self):
        # [0, array, ...] infers as "mixed-integer", which must not count as
        # a scalar column.
        srdf = mixed_srdf_with_arrays()
        srdf["fragment_array"] = [0] + list(srdf["fragment_array"])[1:]
        with pytest.raises(AnnotationCannotFollowError):
            srdf.resize_regions(_widen_row_3(MIXED_LENGTHS))

    def test_mixed_widenable_and_narrow_types_refuse(self):
        rdf, calls = _rdf_with_track(_WideTrack)
        rdf["track"] = [_Track(t.region, calls) if i == 5 else t
                        for i, t in enumerate(rdf["track"])]
        with pytest.raises(AnnotationCannotFollowError, match="'track'"):
            rdf.expand_regions(5, 6)
        assert calls == []

    def test_scalar_columns_are_carried_unchanged(self):
        srdf = mixed_srdf_with_arrays()
        srdf["name"] = [f"r{i}" if i % 2 else None for i in range(len(srdf))]
        srdf["blob"] = [b"x"] * len(srdf)
        out = srdf.truncate_regions(7, 2, strand_aware=True)
        assert list(out["name"]) == list(srdf["name"])
        assert list(out["blob"]) == list(srdf["blob"])
        _assert_arrays_follow(srdf, out)

    def test_ndarray_fragment_array_column_is_carried_unchanged(self):
        """A column named fragment_array that holds plain ndarrays is not an
        annotation column: a shrinking and a widening op both proceed and
        carry the values."""
        srdf = mixed_srdf_with_arrays()
        values = [np.zeros(3) for _ in range(len(srdf))]
        srdf["fragment_array"] = values
        out = srdf.resize_regions(50)
        assert list(out.stop - out.start) == [50] * 6
        assert all(a is b for a, b in zip(out["fragment_array"], values))
        out = srdf.expand_regions(5, 6)
        assert list(out.stop - out.start) == [n + 11 for n in MIXED_LENGTHS]
        assert all(a is b for a, b in zip(out["fragment_array"], values))


class TestTwoAnnotationColumns:
    """Discovery collects every annotation column; each column follows on
    its own hook and refuses on its own can_widen."""

    @staticmethod
    def _srdf_with_track(cls, first="fragment_array"):
        srdf = mixed_srdf_with_arrays()
        calls = []
        srdf["track"] = [cls(r, calls) for r in srdf.iter_regions()]
        cols = [c for c in srdf.columns if c not in ("fragment_array", "track")]
        order = ["fragment_array", "track"]
        if first == "track":
            order.reverse()
        return srdf[cols + order], calls

    @pytest.mark.parametrize("first", ["fragment_array", "track"])
    def test_both_columns_follow(self, first):
        srdf, calls = self._srdf_with_track(_Track, first)
        out = srdf.truncate_regions(7, 2, strand_aware=True)
        _assert_arrays_follow(srdf, out)
        assert len(calls) == 6
        for t, r in zip(out["track"], out.iter_regions()):
            assert t.region == r

    @pytest.mark.parametrize("first", ["fragment_array", "track"])
    def test_widening_refuses_on_the_narrow_column(self, first):
        """fragment_array cannot widen and the track can, in either column
        order: the refusal names fragment_array and no hook runs."""
        srdf, calls = self._srdf_with_track(_WideTrack, first)
        coords = pd.DataFrame(srdf[["contig", "start", "stop", "strand"]]).copy()
        arrays = list(srdf["fragment_array"])
        with pytest.raises(AnnotationCannotFollowError) as e:
            srdf.expand_regions(5, 6)
        assert e.value.column == "fragment_array"
        assert e.value.method == "expand_regions"
        assert calls == []
        _assert_untouched(srdf, coords, arrays)

    @pytest.mark.parametrize("narrow", ["a", "b"])
    def test_widenable_plus_narrow_refuses_on_the_narrow_one(self, narrow):
        rdf = mixed_rdf()
        calls = []
        for col in ("a", "b"):
            cls = _Track if col == narrow else _WideTrack
            rdf[col] = [cls(r, calls) for r in rdf.iter_regions()]
        with pytest.raises(AnnotationCannotFollowError) as e:
            rdf.expand_regions(5, 6)
        assert e.value.column == narrow
        assert calls == []

    def test_both_narrow_refuses_naming_the_first(self):
        rdf = mixed_rdf()
        calls = []
        for col in ("a", "b"):
            rdf[col] = [_Track(r, calls) for r in rdf.iter_regions()]
        with pytest.raises(AnnotationCannotFollowError) as e:
            rdf.expand_regions(5, 6)
        assert e.value.column == "a"
        assert calls == []

    def test_both_widenable_follow_a_widening(self):
        rdf = mixed_rdf()
        calls = []
        for col in ("a", "b"):
            rdf[col] = [_WideTrack(r, calls) for r in rdf.iter_regions()]
        out = rdf.expand_regions(5, 6)
        assert len(calls) == 12
        for col in ("a", "b"):
            assert [(t.region.start, t.region.stop) for t in out[col]] == [
                (s - 5, s + n + 6) for s, n in zip(MIXED_STARTS, MIXED_LENGTHS)]


class TestLiftOverRefusesPositionalAnnotations:
    """Owner, 2026-12-01: lift_over refuses while ANY positional annotation
    is attached, found by the same protocol discovery as geometry. Lifting
    fragment arrays is 2.1+."""

    def test_refuses_fragment_arrays(self):
        srdf = mixed_srdf_with_arrays("hg19", "chr1", REF_OFFSET)
        with pytest.raises(AnnotationCannotFollowError) as e:
            srdf.lift_over("hg38")
        assert e.value.column == "fragment_array"
        assert e.value.method == "lift_over"
        assert "re-attach" in str(e.value) and "hg19" in str(e.value)

    def test_refuses_a_non_fragment_annotation(self):
        rdf = mixed_rdf("hg19", "chr1", REF_OFFSET)
        calls = []
        rdf["track"] = [_Track(r, calls) for r in rdf.iter_regions()]
        with pytest.raises(AnnotationCannotFollowError, match="'track'"):
            rdf.lift_over("hg38")
        assert calls == []

    def test_refuses_even_an_annotation_that_can_widen(self):
        rdf = mixed_rdf("hg19", "chr1", REF_OFFSET)
        rdf["track"] = [_WideTrack(r, []) for r in rdf.iter_regions()]
        with pytest.raises(AnnotationCannotFollowError):
            rdf.lift_over("hg38")

    def test_non_positional_object_column_does_not_block(self):
        """A column named fragment_array that holds no annotation is not
        discovered: the refusal keys on the protocol, not the name."""
        srdf = mixed_srdf_with_arrays("hg19", "chr1", REF_OFFSET)
        srdf["fragment_array"] = [np.zeros(3) for _ in range(len(srdf))]
        out = srdf.lift_over("hg38")
        assert out.ref == "hg38" and len(out) == len(srdf)
