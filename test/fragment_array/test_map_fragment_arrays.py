"""`SampleAndRegionDataFrame.map_fragment_arrays`."""

import numpy
import pandas as pd
import pytest

from fragmentomics_tools.dataframe import SampleAndRegionDataFrame

REGIONS = [("chr6", 99_119_500 + i * 1_000, 99_119_500 + i * 1_000 + 800)
           for i in range(4)]


def make_srdf(h5):
    return SampleAndRegionDataFrame(
        pd.DataFrame({
            "contig": [c for c, _, _ in REGIONS],
            "start": [s for _, s, _ in REGIONS],
            "stop": [e for _, _, e in REGIONS],
            "sample_id": ["s1"] * len(REGIONS),
            "frag_h5": [h5] * len(REGIONS),
        }),
        ref="hg38",
    )


def keep_first(fa):
    """Drop every fragment but the first: an easy-to-check transform."""
    return fa.subset(numpy.arange(min(fa.n_frags, 1)))


@pytest.mark.parametrize("n_workers", [1, 2])
def test_map_matches_load_callback(small_h5_path, n_workers):
    srdf = make_srdf(small_h5_path).attach_fragment_arrays(n_workers=1, verbose=0)
    assert sum(fa.n_frags for fa in srdf.fragment_array) > len(srdf)

    got = srdf.map_fragment_arrays(keep_first, n_workers=n_workers, verbose=0)
    want = make_srdf(small_h5_path).attach_fragment_arrays(
        n_workers=1, verbose=0, fragment_array_callback=keep_first,
    )
    assert isinstance(got, SampleAndRegionDataFrame)
    assert got.index.equals(srdf.index)
    for g, w, orig in zip(got.fragment_array, want.fragment_array,
                          srdf.fragment_array):
        assert g.n_frags == w.n_frags == min(orig.n_frags, 1)
        assert g.region == w.region
        numpy.testing.assert_array_equal(g.starts, w.starts)
        numpy.testing.assert_array_equal(g.stops, w.stops)


def test_map_leaves_the_input_unchanged(small_h5_path):
    srdf = make_srdf(small_h5_path).attach_fragment_arrays(n_workers=1, verbose=0)
    before = [fa.n_frags for fa in srdf.fragment_array]
    srdf.map_fragment_arrays(keep_first, n_workers=1, verbose=0)
    assert [fa.n_frags for fa in srdf.fragment_array] == before


def test_map_requires_fragment_arrays(small_h5_path):
    with pytest.raises(ValueError, match="attach_fragment_arrays"):
        make_srdf(small_h5_path).map_fragment_arrays(keep_first, n_workers=1)


@pytest.mark.parametrize("n_workers", [1, 2])
def test_map_none_return_raises(small_h5_path, n_workers):
    srdf = make_srdf(small_h5_path).attach_fragment_arrays(n_workers=1, verbose=0)
    with pytest.raises(ValueError, match="fragment array"):
        srdf.map_fragment_arrays(lambda fa: None, n_workers=n_workers, verbose=0)


@pytest.mark.parametrize("n_workers", [1, 2])
def test_map_non_fragment_array_return_raises(small_h5_path, n_workers):
    srdf = make_srdf(small_h5_path).attach_fragment_arrays(n_workers=1, verbose=0)
    with pytest.raises(ValueError, match="fragment array"):
        srdf.map_fragment_arrays(lambda fa: fa.n_frags, n_workers=n_workers, verbose=0)


def test_map_empty_frame_returns_empty_copy(small_h5_path):
    srdf = make_srdf(small_h5_path).attach_fragment_arrays(n_workers=1, verbose=0)
    empty = srdf.iloc[:0]
    got = empty.map_fragment_arrays(keep_first, n_workers=1, verbose=0)
    assert isinstance(got, SampleAndRegionDataFrame)
    assert len(got) == 0
