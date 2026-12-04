"""Migration/verification snippets for the 4a-ii docs update.

Run with:
  PYTHONPATH=<worktree> .../biomarker_env/bin/python snippets_4a_ii.py

Each section is self-contained and prints PASS/FAIL plus the evidence used
in the docs. Exits nonzero if any check fails.
"""
import sys
import traceback

import numpy as np
import pandas as pd

import fragmentomics_tools
from fragmentomics_tools.dataframe import RegionDataFrame, SampleAndRegionDataFrame
from fragmentomics_tools import geometry
from fragmentomics_tools.annotation import AnnotationCannotFollowError, PositionalAnnotation
from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray
from fragmentomics_tools.region import Region

FAILS = []


def check(name, fn):
    print(f"--- {name} ---")
    try:
        fn()
        print("PASS")
    except Exception as e:
        print("FAIL:", repr(e))
        traceback.print_exc()
        FAILS.append(name)
    print()


print("fragmentomics_tools:", fragmentomics_tools.__file__)
print()


def make_rdf(n=3, length=100):
    starts = [1_000_000 + i * 1000 for i in range(n)]
    df = pd.DataFrame(dict(
        contig=["chr1"] * n,
        start=starts,
        stop=[s + length for s in starts],
        strand=["+"] * n,
    ))
    return RegionDataFrame(df, ref="hg38")


def make_fa(region, n_frags=3):
    return RegionFragmentArray(
        starts_0=list(range(n_frags)),
        stops_0=[s + 10 for s in range(n_frags)],
        region=region,
        max_frag_len=100,
    )


# ── 1. `inplace` is gone from the geometry family (B-new) ──────────────

def s1_inplace_removed():
    rdf = make_rdf()
    for call in [
        lambda: rdf.resize_regions(50, inplace=True),
        lambda: rdf.expand_regions(1, 1, inplace=True),
        lambda: rdf.truncate_regions(1, 1, inplace=True),
        lambda: rdf.center_on_summit(inplace=True),
        lambda: rdf.center_regions_on_tf_motif(["CTCF"], inplace=True),
        lambda: geometry.resize_regions(rdf, 50, inplace=True),
        lambda: geometry.expand_regions(rdf, 1, 1, inplace=True),
        lambda: geometry.truncate_regions(rdf, 1, 1, inplace=True),
        lambda: geometry.center_on_summit(rdf, inplace=True),
    ]:
        try:
            call()
        except TypeError as e:
            assert "inplace" in str(e), e
            continue
        raise AssertionError("expected TypeError for inplace=")
    # sort() is NOT part of the geometry family (not in geometry.py) and
    # keeps inplace.
    out = rdf.sort(inplace=False)
    assert out is not None
    assert rdf.sort(inplace=True) is None


check("1. inplace removed from geometry family; sort() keeps it", s1_inplace_removed)


# ── 2. shrink_only -> can_widen (inverted sense) ────────────────────────

def s2_can_widen_rename():
    assert not hasattr(RegionFragmentArray, "shrink_only")
    assert not hasattr(PositionalAnnotation, "shrink_only")
    assert RegionFragmentArray.can_widen is False
    assert PositionalAnnotation.can_widen is False
    fa = make_fa(Region("chr1", 1_000_000, 1_000_100, "+", ref="hg38"))
    assert isinstance(fa, PositionalAnnotation)
    assert fa.can_widen is False


check("2. `shrink_only` renamed `can_widen` (sense inverted)", s2_can_widen_rename)


# ── 3. AnnotationCannotFollowError: ValueError subclass, picklable ─────

def s3_error_shape():
    import pickle
    err = AnnotationCannotFollowError("fragment_array", "expand_regions", "detail text")
    assert isinstance(err, ValueError)
    err2 = pickle.loads(pickle.dumps(err))
    assert err2.column == "fragment_array"
    assert err2.method == "expand_regions"
    assert err2.detail == "detail text"
    assert str(err2) == str(err)


check("3. AnnotationCannotFollowError is ValueError, round-trips pickle (review F2)", s3_error_shape)


# ── 4. Discovery is structural, not name-keyed: works on a PLAIN RDF ───
# with a positional annotation under ANY column name.

def s4_discovery_any_column_any_name():
    rdf = make_rdf(n=1, length=100)
    region = next(rdf.iter_regions())
    rdf = rdf.copy()
    rdf["my_track"] = [make_fa(region)]

    # expand(0, 0) is a no-op: contained trivially, never refuses.
    out = rdf.expand_regions(0, 0)
    assert out["my_track"].iloc[0] is rdf["my_track"].iloc[0]

    # Any actual widen refuses, even though the column is not named
    # "fragment_array" and this is not a SampleAndRegionDataFrame.
    try:
        rdf.expand_regions(0, 5)
        raise AssertionError("expected AnnotationCannotFollowError")
    except AnnotationCannotFollowError as e:
        assert e.column == "my_track"
        assert e.method == "expand_regions"
        msg = str(e)

    # Calling the geometry free function directly gives the identical
    # refusal -- it is the same code path as the method.
    try:
        geometry.expand_regions(rdf, 0, 5)
        raise AssertionError("expected AnnotationCannotFollowError from free function")
    except AnnotationCannotFollowError as e2:
        assert str(e2) == msg


check("4. discovery is structural: any column, any name, plain RDF", s4_discovery_any_column_any_name)


# ── 5. The four SRDF geometry overrides are gone: SRDF uses the base ───

def s5_overrides_deleted():
    for name in (
        "_resize_region_boundaries", "expand_regions", "resize_regions",
        "bin_regions_into_windows",
    ):
        assert name not in vars(SampleAndRegionDataFrame), name
        assert getattr(SampleAndRegionDataFrame, name) is getattr(RegionDataFrame, name)


check("5. SRDF no longer overrides the four geometry methods", s5_overrides_deleted)


# ── 6. lift_over refuses on ANY positional annotation, on a PLAIN RDF ──
# (B19-adjacent: on 1.5.0/main this did not raise, because the refusal was
# an SRDF-only override keyed on a column literally named "fragment_array".)

def s6_lift_over_generalised():
    rdf = make_rdf(n=1, length=100)
    region = next(rdf.iter_regions())
    rdf = rdf.copy()
    rdf["my_track"] = [make_fa(region)]
    try:
        rdf.lift_over("hg19")
    except AnnotationCannotFollowError as e:
        assert e.method == "lift_over"
        assert e.column == "my_track"
    else:
        raise AssertionError("expected AnnotationCannotFollowError")

    # SRDF no longer has its own lift_over override either.
    assert "lift_over" not in vars(SampleAndRegionDataFrame)


check("6. lift_over refuses on any positional annotation, any column name", s6_lift_over_generalised)


# ── 7. center_on_summit: the ONLY contained move is the identity move ──

def s7_center_on_summit_span():
    rdf = make_rdf(n=1, length=100)
    region = next(rdf.iter_regions())
    rdf = rdf.copy()
    rdf["fragment_array"] = [make_fa(region)]
    rdf["summit"] = [int(region.start) + 50]  # already centred: L // 2

    out = rdf.center_on_summit()
    assert out["fragment_array"].iloc[0] is rdf["fragment_array"].iloc[0]
    assert int(out.start.iloc[0]) == int(rdf.start.iloc[0])

    rdf2 = rdf.copy()
    rdf2["summit"] = [int(region.start) + 57]  # off-centre: real move
    try:
        rdf2.center_on_summit()
    except AnnotationCannotFollowError as e:
        assert e.method == "center_on_summit"
    else:
        raise AssertionError(
            "expected AnnotationCannotFollowError: a same-length move off "
            "the identity shift can never stay inside its own span"
        )


check(
    "7. center_on_summit: with arrays attached, only a no-op summit succeeds",
    s7_center_on_summit_span,
)

print("=" * 60)
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("ALL PASS")
