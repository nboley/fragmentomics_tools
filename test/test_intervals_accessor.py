"""The ``df.intervals`` accessor: bound free functions and ``overlapping``."""
import inspect
import subprocess
import sys

import pandas as pd
import pytest

from fragmentomics_tools import intervals
from fragmentomics_tools.dataframe import RegionDataFrame
from fragmentomics_tools.region import Region


def _a_plain():
    return pd.DataFrame({
        "contig": ["chr1", "chr1", "chr1", "chr2", "chr1"],
        "start": [100, 400, 1000, 50, 2000],
        "stop": [300, 600, 1200, 150, 2100],
        "strand": ["+", "-", "+", "+", "."],
        "name": ["r0", "r1", "r2", "r3", "r4"],
    })


def _b_plain():
    return pd.DataFrame({
        "contig": ["chr1", "chr1", "chr2"],
        "start": [250, 1150, 500],
        "stop": [450, 1500, 600],
        "strand": ["+", "+", "-"],
    })


def _frames():
    yield _a_plain(), _b_plain()
    yield (RegionDataFrame(_a_plain(), ref="hg38"),
           RegionDataFrame(_b_plain(), ref="hg38"))


def _equal(x, y):
    if isinstance(x, pd.Series):
        pd.testing.assert_series_equal(x, y)
    else:
        assert type(x) is type(y)
        pd.testing.assert_frame_equal(pd.DataFrame(x), pd.DataFrame(y))


CALLS = [
    ("overlaps", True, {}),
    ("overlaps", True, {"same_strand": True}),
    ("overlap_indices", True, {"how": "outer", "pad": 10}),
    ("nearest", True, {"k": 2}),
    ("cluster", True, {"min_dist": 0}),
    ("cluster", False, {"min_dist": 500}),
    ("merge", False, {"min_dist": 200}),
]


@pytest.mark.parametrize("name,takes_b,kwargs", CALLS)
def test_accessor_matches_free_function(name, takes_b, kwargs):
    fn = getattr(intervals, name)
    for a, b in _frames():
        # Both argument positions: the frame owning the accessor is always
        # the free function's first argument.
        for x, y in ((a, b), (b, a)):
            args = (y,) if takes_b else ()
            _equal(getattr(x.intervals, name)(*args, **kwargs),
                   fn(x, *args, **kwargs))


def test_every_public_frame_function_is_bound():
    public = {
        n for n, f in vars(intervals).items()
        if inspect.isfunction(f) and not n.startswith("_")
        and f.__module__ == intervals.__name__
    }
    assert public == set(intervals._ACCESSOR_FUNCTIONS)


@pytest.mark.parametrize("name", intervals._ACCESSOR_FUNCTIONS)
def test_signature_and_doc_preserved(name):
    fn = getattr(intervals, name)
    method = getattr(_a_plain().intervals, name)
    full = list(inspect.signature(fn).parameters.values())
    assert list(inspect.signature(method).parameters.values()) == full[1:]
    assert method.__doc__ == fn.__doc__
    assert method.__name__ == name


def test_registration_does_not_import_dataframe():
    code = (
        "import sys, pandas as pd\n"
        "import fragmentomics_tools.intervals\n"
        "assert 'fragmentomics_tools.dataframe' not in sys.modules\n"
        "assert hasattr(pd.DataFrame(), 'intervals')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_registered_by_dataframe_import():
    code = (
        "import pandas as pd\n"
        "import fragmentomics_tools.dataframe\n"
        "assert hasattr(pd.DataFrame(), 'intervals')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_anti_join_idiom_equivalence():
    """``a[~a.intervals.overlaps(b)]`` selects the same rows, in the same
    order, as ``a.iloc[overlap_indices(a, b, how="anti").a_pos]``, also when
    the index has duplicate labels."""
    for a, b in _frames():
        for frame in (a, a.set_axis([0, 0, 1, 1, 2])):
            old = frame.iloc[
                intervals.overlap_indices(frame, b, how="anti").a_pos
            ]
            new = frame[~frame.intervals.overlaps(b)]
            _equal(new, old)
            assert list(new["name"]) == ["r3", "r4"]


# ── overlapping ──────────────────────────────────────────────────────

def test_overlapping_subset_and_chaining():
    """Rows of the first frame that overlap every later frame, once each,
    with the first frame's columns only -- a subset, not a join.

    Coordinates are half-open [start, stop); two intervals overlap when
    max(starts) < min(stops).
    """
    rdf_1 = RegionDataFrame.from_regions(
        [
            Region("chr1", 1000, 1500),  # R0: overlaps B0 only
            Region("chr1", 2000, 2100),  # R1: overlaps B0 only
            Region("chr1", 5000, 6000),  # R2: overlaps BOTH B2 and B3
            Region("chr1", 9000, 9100),  # R3: overlaps nothing in B
            Region("chr1", 2100, 2200),  # R4: book-ended at B0's stop -> no overlap
        ],
        ref="hg19",
    )
    rdf_2 = RegionDataFrame.from_regions(
        [
            Region("chr1", 1300, 2100),  # B0
            Region("chr3", 4000, 4100),  # B1: overlaps nothing in A
            Region("chr1", 5000, 5500),  # B2
            Region("chr1", 5400, 6000),  # B3
        ],
        ref="hg19",
    )

    # Two-frame subset: R3 and R4 are dropped (no overlap); R2 appears ONCE
    # even though it overlaps two B rows.
    two_frame = rdf_1.intervals.overlapping(rdf_2)
    assert isinstance(two_frame, RegionDataFrame)
    assert list(two_frame.columns) == list(rdf_1.columns)
    assert len(two_frame) == 3
    assert list(two_frame.iter_regions()) == [
        Region("chr1", 1000, 1500, ref="hg19"),
        Region("chr1", 2000, 2100, ref="hg19"),
        Region("chr1", 5000, 6000, ref="hg19"),
    ]

    # Three-frame chaining: R1 overlaps B0 but nothing in the third frame,
    # so it drops out; R0 and R2 overlap both later frames.
    rdf_3 = RegionDataFrame.from_regions(
        [
            Region("chr1", 1000, 1600),  # C0: overlaps R0
            Region("chr1", 5100, 5900),  # C1: overlaps R2
            Region("chr3", 4000, 4100),  # C2: overlaps nothing kept
        ],
        ref="hg19",
    )
    three_frame = rdf_1.intervals.overlapping(rdf_2, rdf_3)
    assert list(three_frame.columns) == list(rdf_1.columns)
    assert len(three_frame) == 2
    assert list(three_frame.iter_regions()) == [
        Region("chr1", 1000, 1500, ref="hg19"),
        Region("chr1", 5000, 6000, ref="hg19"),
    ]


def test_overlapping_no_others_returns_copy():
    rdf = RegionDataFrame(
        pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
        ref="hg38",
    )
    result = rdf.intervals.overlapping()
    assert result is not rdf
    assert isinstance(result, RegionDataFrame)
    pd.testing.assert_frame_equal(pd.DataFrame(result), pd.DataFrame(rdf))


def test_overlapping_empty_other_gives_empty_result():
    rdf = RegionDataFrame(
        pd.DataFrame({"contig": ["chr1"], "start": [100], "stop": [200]}),
        ref="hg38",
    )
    empty = rdf.iloc[[]]
    result = rdf.intervals.overlapping(empty)
    assert isinstance(result, RegionDataFrame)
    assert len(result) == 0
    assert list(result.columns) == list(rdf.columns)
    assert len(empty.intervals.overlapping(rdf)) == 0


def test_overlapping_same_strand():
    a, b = _a_plain(), _b_plain()
    # r0 (+) overlaps b0 (+); r1 (-) overlaps b0 (+); r2 (+) overlaps b1 (+).
    assert list(a.intervals.overlapping(b)["name"]) == ["r0", "r1", "r2"]
    assert list(a.intervals.overlapping(b, same_strand=True)["name"]) == [
        "r0", "r2",
    ]


def test_overlapping_keeps_duplicated_index_and_order():
    a = _a_plain().set_axis([7, 7, 3, 3, 7])
    result = a.intervals.overlapping(_b_plain())
    assert list(result.index) == [7, 7, 3]
    assert list(result["name"]) == ["r0", "r1", "r2"]
