"""`RegionDataFrame.five_prime_ends` / `three_prime_ends`.

Expected coordinates are derived by hand from 0-based half-open intervals:
the 5' base of a + region [s, e) is s and of a - region is e - 1; the 3'
base is the other end. A `.` strand counts as +.
"""

import pandas as pd
import pytest

from fragmentomics_tools.dataframe import RegionDataFrame


def make_rdf():
    return RegionDataFrame(
        pd.DataFrame({
            "contig": ["chr1", "chr1", "chr1"],
            "start": [1_001_000, 1_005_000, 1_009_000],
            "stop": [1_002_000, 1_006_000, 1_009_500],
            "strand": ["+", "-", "."],
            "name": ["plus", "minus", "none"],
        }),
        ref="hg38",
    )


def test_five_prime_ends():
    got = make_rdf().five_prime_ends()
    assert got["start"].tolist() == [1_001_000, 1_005_999, 1_009_000]
    assert got["stop"].tolist() == [1_001_001, 1_006_000, 1_009_001]
    assert got["name"].tolist() == ["plus", "minus", "none"]


def test_three_prime_ends():
    got = make_rdf().three_prime_ends()
    assert got["start"].tolist() == [1_001_999, 1_005_000, 1_009_499]
    assert got["stop"].tolist() == [1_002_000, 1_005_001, 1_009_500]


def test_ends_do_not_modify_the_input():
    rdf = make_rdf()
    rdf.five_prime_ends()
    rdf.three_prime_ends()
    assert rdf["start"].tolist() == [1_001_000, 1_005_000, 1_009_000]
    assert rdf["stop"].tolist() == [1_002_000, 1_006_000, 1_009_500]


def oriented_index(row, pos):
    """Index of genomic base `pos` counted from the row's 5' end."""
    if row.strand == "-":
        return row.stop - 1 - pos
    return pos - row.start


@pytest.mark.parametrize("n", [1, 2, 15, 16, 32768, 32769])
@pytest.mark.parametrize("end", ["five", "three"])
def test_resized_end_sits_at_n_over_2(n, end):
    """D14: after resize_regions(N) the anchor base is at oriented index N//2."""
    rdf = make_rdf()
    ends = getattr(rdf, f"{end}_prime_ends")()
    # by hand: 5' is + start, - stop - 1, . start; 3' is the other end
    anchors = {
        "five": [1_001_000, 1_005_999, 1_009_000],
        "three": [1_001_999, 1_005_000, 1_009_499],
    }[end]
    windows = ends.resize_regions(n)
    for row, pos in zip(windows.itertuples(), anchors):
        assert row.stop - row.start == n
        assert oriented_index(row, pos) == n // 2, (row, pos)
