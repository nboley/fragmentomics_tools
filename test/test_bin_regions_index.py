"""bin_regions_into_windows keeps the input index labels and name."""

import pandas as pd
import pytest

from fragmentomics_tools.dataframe import RegionDataFrame


def _two_regions(index):
    return RegionDataFrame(
        pd.DataFrame(
            {"contig": ["chr1", "chr2"], "start": [0, 1000], "stop": [500, 1500]},
            index=index,
        ),
        ref="hg38",
    )


def test_bin_regions_with_named_index_keeps_labels():
    rdf = _two_regions(pd.Index(["a", "b"], name="site"))
    rv = rdf.bin_regions_into_windows(250)
    assert rv.index.name == "site"
    assert list(rv.index) == ["a", "a", "b", "b"]
    assert list(rv["start"]) == [0, 250, 1000, 1250]
    assert list(rv["stop"]) == [250, 500, 1250, 1500]


def test_bin_regions_with_unnamed_index_keeps_labels():
    rdf = _two_regions(pd.Index([7, 3]))
    rv = rdf.bin_regions_into_windows(250)
    assert rv.index.name is None
    assert list(rv.index) == [7, 7, 3, 3]
    assert "index" not in rv.columns


def test_bin_regions_refuses_multiindex():
    rdf = _two_regions(
        pd.MultiIndex.from_tuples([("s", 1), ("s", 2)], names=["x", "y"])
    )
    with pytest.raises(ValueError, match="MultiIndex"):
        rdf.bin_regions_into_windows(250)
