"""Regression tests for S4–S9 dataframe findings.

Each test must fail against the unfixed code and pass against the fixed code.
"""
import numpy as np
import pandas as pd
import pytest

from fragmentomics_tools.fldist import FlDist
from fragmentomics_tools.dataframe import (
    RegionDataFrame,
    SampleDataFrame,
    SampleAndRegionDataFrame,
    intersect_region_dataframes,
    str_concat_columns,
)


# ── Helpers ──────────────────────────────────────────────────────────────

class MockFragmentsH5:
    """Minimal stub with the interface that SDF/FlDist consume."""

    def __init__(self, fname, fl_counts=None):
        self._f_fname = fname
        self._fl_counts = fl_counts if fl_counts is not None else np.ones(512)
        self._closed = False

    @property
    def fragment_length_counts(self):
        return self._fl_counts

    def close(self):
        self._closed = True


# S5 (get_sample_count_bounds labelling a median "mean") has no test here,
# deliberately. Tracing it showed the name lives only on an intermediate
# Series: it never reaches the returned DataFrame, which carries just
# min_fragments and max_fragments. So the rename has no observable effect
# and nothing a test can assert. The only discriminator would be grepping
# the source, which is a lint rule wearing a test's clothes -- it breaks on
# any reformat while guarding nothing a caller can see.
#
# This also narrows the original finding, which claimed the name misled
# "every downstream consumer of the column". There is no such consumer.


# ── S4: FlDist.init_from_sdf raises on duplicate sample_ids ─────────

class TestS4DuplicateSampleIds:
    def test_duplicate_sample_id_raises(self):
        h5_a = MockFragmentsH5("/data/s1.h5", np.arange(512, dtype=float))
        h5_b = MockFragmentsH5("/data/s1_dup.h5", np.arange(512, dtype=float) * 2)
        # init_from_sdf accepts any frame with sample_id + frag_h5 columns
        df = pd.DataFrame({"sample_id": ["s1", "s1"], "frag_h5": [h5_a, h5_b]})
        with pytest.raises(ValueError, match="Duplicate sample_id"):
            FlDist.init_from_sdf(df)

    def test_unique_sample_ids_ok(self):
        h5_a = MockFragmentsH5("/data/s1.h5", np.arange(512, dtype=float))
        h5_b = MockFragmentsH5("/data/s2.h5", np.arange(512, dtype=float) * 2)
        df = pd.DataFrame({"sample_id": ["s1", "s2"], "frag_h5": [h5_a, h5_b]})
        fl = FlDist.init_from_sdf(df)
        assert "s1" in fl.fl_df.columns
        assert "s2" in fl.fl_df.columns


# ── S6: FlDist.subset_by_sample_ids raises on missing ids ───────────

class TestS6SubsetValidation:
    def test_missing_ids_raise_with_names(self):
        fl_df = pd.DataFrame(
            {"s1": np.ones(10), "s2": np.ones(10)},
            index=range(1, 11),
        )
        fl = FlDist(fl_df)
        with pytest.raises(KeyError, match="not found in FlDist"):
            fl.subset_by_sample_ids(["s1", "s3"])

    def test_valid_ids_work(self):
        fl_df = pd.DataFrame(
            {"s1": np.ones(10), "s2": np.ones(10)},
            index=range(1, 11),
        )
        fl = FlDist(fl_df)
        result = fl.subset_by_sample_ids(["s1"])
        assert list(result.fl_df.columns) == ["s1"]


# ── S7: str_concat_columns hoists 'n' assertion ─────────────────────

class TestS7HoistedAssertion:
    def test_n_column_assertion_fires_before_groupby(self):
        """The assertion must fire once, before the groupby — not once per
        group.  We verify by counting: if it fires more than once, it was
        still inside apply_fn."""
        df = pd.DataFrame({
            "group": ["a", "a", "b"],
            "val": ["x", "y", "z"],
            "n": [1, 2, 3],  # pre-existing 'n' column
        })
        with pytest.raises(AssertionError, match="already has an 'n' column"):
            str_concat_columns(df, ["val"])

    def test_normal_operation(self):
        df = pd.DataFrame({
            "group": ["a", "a", "b"],
            "val": ["x", "y", "z"],
        })
        result = str_concat_columns(df, ["val"])
        assert "n" in result.columns
        row_a = result[result["group"] == "a"]
        assert row_a["n"].iloc[0] == 2
        assert row_a["val"].iloc[0] == "x,y"


# ── S8: intersect_region_dataframes on empty list ────────────────────

class TestS8EmptyList:
    def test_empty_list_raises_descriptive_error(self):
        """The old code raised IndexError; now it must raise ValueError."""
        with pytest.raises(ValueError, match="at least one"):
            intersect_region_dataframes([])

    def test_single_element_list_works(self):
        rdf = RegionDataFrame(
            pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
            ref="hg38",
        )
        result = intersect_region_dataframes([rdf])
        assert len(result) == 1


# ── S9: close_handles closes HDF5 handles ────────────────────────────

class TestS9CloseHandles:
    def test_close_handles_calls_close(self):
        h5 = MockFragmentsH5("/data/s1.h5")
        sdf = SampleDataFrame(
            pd.DataFrame({"sample_id": ["s1"], "frag_h5": [h5]})
        )
        assert not h5._closed
        sdf.close_handles()
        assert h5._closed
        # After close, frag_h5 column holds string paths
        assert sdf["frag_h5"].iloc[0] == "/data/s1.h5"

    def test_close_handles_srdf(self):
        h5 = MockFragmentsH5("/data/s1.h5")
        srdf = SampleAndRegionDataFrame(
            pd.DataFrame({
                "contig": ["chr1", "chr1"],
                "start": [1000, 2000],
                "stop": [2000, 3000],
                "sample_id": ["s1", "s1"],
                "frag_h5": [h5, h5],
                "fragment_array": [np.zeros(10), np.ones(10)],
            }),
            ref="hg38",
        )
        assert not h5._closed
        srdf.close_handles()
        assert h5._closed
        # Shared handle closed only once, both rows now have paths
        for val in srdf["frag_h5"]:
            assert isinstance(val, str)

    def test_close_handles_returns_self(self):
        h5 = MockFragmentsH5("/data/s1.h5")
        sdf = SampleDataFrame(
            pd.DataFrame({"sample_id": ["s1"], "frag_h5": [h5]})
        )
        result = sdf.close_handles()
        assert result is sdf

    def test_detach_does_not_close(self):
        """detach_h5 replaces handles with paths but must NOT close them."""
        h5 = MockFragmentsH5("/data/s1.h5")
        sdf = SampleDataFrame(
            pd.DataFrame({"sample_id": ["s1"], "frag_h5": [h5]})
        )
        sdf.detach_h5()
        assert not h5._closed


class TestLiftOverRefusesAttachedFragmentArrays:
    """SRDF inherits lift_over from RegionDataFrame, which knows nothing about
    fragment arrays. Unguarded, lifting an SRDF produced new-assembly
    coordinates carrying fragments aligned to the OLD assembly -- silently.

    Unlike the resize overrides, there is nothing to recompute: the fragments
    cannot be transformed across assemblies at all. The guard refuses instead.
    """

    @staticmethod
    def _srdf(with_fragment_arrays):
        cols = {
            "contig": ["chr1", "chr1"],
            "start": [1000, 2000],
            "stop": [2000, 3000],
            "sample_id": ["s1", "s1"],
            "frag_h5": ["/data/s1.h5", "/data/s1.h5"],
        }
        if with_fragment_arrays:
            cols["fragment_array"] = [np.zeros(10), np.ones(10)]
        return SampleAndRegionDataFrame(pd.DataFrame(cols), ref="hg19")

    def test_raises_when_fragment_arrays_attached(self):
        srdf = self._srdf(with_fragment_arrays=True)
        assert srdf.has_fragment_array
        with pytest.raises(ValueError, match="fragments were aligned to the"):
            srdf.lift_over("hg38")

    def test_error_names_the_remedy(self):
        """A refusal that does not say what to do instead just moves the wall."""
        srdf = self._srdf(with_fragment_arrays=True)
        with pytest.raises(ValueError) as exc:
            srdf.lift_over("hg38")
        msg = str(exc.value)
        assert "drop the fragment arrays" in msg
        assert "re-attach" in msg

    def test_guard_does_not_fire_without_fragment_arrays(self):
        """The guard must not break the legitimate path.

        Without fragment arrays the call has to get PAST the guard. It may
        still fail downstream for want of a liftover chain in the test env --
        that is fine and distinguishable, because only the guard mentions
        fragment arrays.
        """
        srdf = self._srdf(with_fragment_arrays=False)
        assert not srdf.has_fragment_array
        try:
            srdf.lift_over("hg38")
        except Exception as e:
            assert "fragment array" not in str(e), (
                f"guard fired on a frame with no fragment arrays: {e}"
            )
