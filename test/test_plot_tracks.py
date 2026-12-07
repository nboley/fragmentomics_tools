"""Rendering tests for fragmentomics_tools.plot.tracks.

Every test renders with the Agg backend and inspects the resulting artists and
axes, never image pixels.
"""
import copy

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import colors as mcolors
from matplotlib import pyplot

from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray
from fragmentomics_tools.plot import tracks as tracks_module
from fragmentomics_tools.plot.tracks import (
    CoverageDifferenceTrack,
    CoverageTrack,
    OverlaidTracks,
    PeakTrack,
    StrandSplitCoverageTrack,
    Tracks,
    VectorTrack,
    VLine,
    smooth1d,
)

REGION_LEN = 200


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    pyplot.close("all")


@pytest.fixture
def fa():
    from fragmentomics_tools.region import Region

    rng = np.random.default_rng(0)
    n = 400
    starts = rng.integers(0, REGION_LEN, n)
    lengths = rng.integers(30, 150, n)
    strands = rng.choice(["+", "-"], n)
    return RegionFragmentArray(
        starts_0=starts,
        stops_0=starts + lengths,
        region=Region("chr1", 1000, 1000 + REGION_LEN),
        max_frag_len=511,
        fragment_strands=strands,
    )


def _render(track_or_tracks, **plot_kwargs):
    tracks = track_or_tracks if isinstance(track_or_tracks, Tracks) else Tracks([track_or_tracks])
    return tracks.plot(**plot_kwargs)


def _data_lines(ax):
    """Lines that carry a series (not axvline/axhline)."""
    return [l for l in ax.get_lines() if len(l.get_xdata()) > 2]


# --- StrandSplitCoverageTrack ------------------------------------------------


def test_strand_split_has_fwd_rev_and_difference(fa):
    track = StrandSplitCoverageTrack(fa, name="s", fraction=(40, 80), smooth_window=5)
    subs = track.tracks_to_overlay
    assert [type(t) for t in subs] == [CoverageTrack, CoverageTrack, CoverageDifferenceTrack]
    assert [t.strand for t in subs[:2]] == ["+", "-"]
    assert all(t.fraction == (40, 80) and t.smooth_window == 5 for t in subs)

    fig, axes = _render(track)
    lines = _data_lines(axes[0])
    assert len(lines) == 3
    assert [mcolors.to_hex(l.get_color()) for l in lines] == [
        mcolors.to_hex(c) for c in tracks_module.STRAND_SPLIT_COLORS
    ]
    fwd, rev, diff = (l.get_ydata() for l in lines)
    np.testing.assert_allclose(diff, rev - fwd)


@pytest.fixture
def fa_rev_heavy():
    """Three minus-strand fragments per plus-strand one, so rev - fwd sums positive."""
    from fragmentomics_tools.region import Region

    rng = np.random.default_rng(1)
    n = 400
    starts = rng.integers(0, REGION_LEN, n)
    lengths = rng.integers(30, 150, n)
    strands = np.where(np.arange(n) % 4 == 0, "+", "-")
    return RegionFragmentArray(
        starts_0=starts,
        stops_0=starts + lengths,
        region=Region("chr1", 1000, 1000 + REGION_LEN),
        max_frag_len=511,
        fragment_strands=strands,
    )


def test_coverage_difference_refuses_bootstrap(fa_rev_heavy):
    with pytest.raises(ValueError, match="n_boot_coverage must be 0"):
        CoverageDifferenceTrack(fa_rev_heavy, n_boot_coverage=5)


def test_coverage_difference_refuses_array_with_its_own_message():
    with pytest.raises(ValueError, match="CoverageDifferenceTrack needs a fragment array"):
        _render(CoverageDifferenceTrack(np.ones(REGION_LEN)))


def test_strand_split_bootstraps_strand_tracks_only(fa_rev_heavy):
    track = StrandSplitCoverageTrack(fa_rev_heavy, name="s", n_boot_coverage=3, seed=0)
    fwd, rev, diff = track.tracks_to_overlay
    assert diff._build_coverage(coverage_type="midpoint").sum() > 0
    assert (fwd.n_boot_coverage, rev.n_boot_coverage, diff.n_boot_coverage) == (3, 3, 0)

    fig, axes = _render(track)
    # each strand: 1 line + 3 resamples; difference: 1 line
    lines = _data_lines(axes[0])
    assert len(lines) == 9
    diff_hex = mcolors.to_hex(tracks_module.STRAND_SPLIT_COLORS[2])
    assert sum(mcolors.to_hex(l.get_color()) == diff_hex for l in lines) == 1


def test_strand_split_colors_argument(fa):
    cols = ("#00ff00", "#ff00ff", "#00ffff")
    track = StrandSplitCoverageTrack(fa, name="s", colors=cols)
    assert [t.color for t in track.tracks_to_overlay] == list(cols)


def test_strand_split_default_colors_readable_on_dark():
    for c in tracks_module.STRAND_SPLIT_COLORS:
        r, g, b = mcolors.to_rgb(c)
        # relative luminance well above the black background
        assert 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.35


# --- CoverageTrack default colours -------------------------------------------


def _luminance(color):
    r, g, b = mcolors.to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_coverage_track_default_colors_readable_on_dark():
    for coverage_type, color in CoverageTrack.coverage_type_to_color:
        assert _luminance(color) > 0.35, coverage_type


def test_overlay_colors_readable_on_dark_and_distinct():
    assert len({mcolors.to_hex(c) for c in tracks_module.OVERLAY_COLORS}) == len(
        tracks_module.OVERLAY_COLORS
    )
    for c in tracks_module.OVERLAY_COLORS:
        assert _luminance(c) > 0.35, c


def _line_colors(ax):
    return [mcolors.to_hex(l.get_color()) for l in _data_lines(ax)]


def test_overlay_renders_the_same_twice_without_mutating_subtracks(fa):
    a = CoverageTrack(fa, name="a")
    b = CoverageTrack(fa, name="b", coverage_type="fragment")
    overlay = OverlaidTracks([a, b])
    fig, axes = _render(overlay)
    first = _line_colors(axes[0])
    fig, axes = _render(overlay)
    second = _line_colors(axes[0])
    assert first == second
    assert a.color is None and b.color is None
    assert all(_luminance(c) > 0.35 for c in first)


def test_overlay_same_type_subtracks_get_distinct_colors(fa):
    overlay = OverlaidTracks([CoverageTrack(fa, name="a"), CoverageTrack(fa, name="b")])
    fig, axes = _render(overlay)
    first, second = _line_colors(axes[0])
    assert first != second


def test_overlay_uncoloured_subtrack_avoids_explicit_colors(fa):
    white = mcolors.to_hex("white")
    overlay = OverlaidTracks([CoverageTrack(fa, color="white"), CoverageTrack(fa)])
    fig, axes = _render(overlay)
    first, second = _line_colors(axes[0])
    assert first == white and second != white


def test_chained_overlay_add_gives_distinct_colors(fa):
    a = CoverageTrack(fa, name="a")
    b = CoverageTrack(fa, name="b")
    c = CoverageTrack(fa, name="c")
    fig, axes = _render(a + b + c)
    colors = _line_colors(axes[0])
    assert len(set(colors)) == 3


def test_sum_overlay_gives_distinct_colors(fa):
    a = CoverageTrack(fa, name="a")
    b = CoverageTrack(fa, name="b")
    c = CoverageTrack(fa, name="c")
    fig, axes = _render(sum([a, b, c]))
    colors = _line_colors(axes[0])
    assert len(set(colors)) == 3


def test_flat_overlay_of_three_unchanged(fa):
    a = CoverageTrack(fa, name="a")
    b = CoverageTrack(fa, name="b")
    c = CoverageTrack(fa, name="c")
    overlay = OverlaidTracks([a, b, c])
    fig, axes = _render(overlay)
    colors = _line_colors(axes[0])
    assert len(set(colors)) == 3


def test_overlay_avoids_multitype_tracks_per_type_colors(fa):
    from fragmentomics_tools.plot.tracks import EndpointCoverageTrack

    endpoint = EndpointCoverageTrack(fa, name="ends")
    m1 = CoverageTrack(fa, name="m1")
    m2 = CoverageTrack(fa, name="m2")
    overlay = OverlaidTracks([endpoint, m1, m2])
    fig, axes = _render(overlay)
    colors = _line_colors(axes[0])
    assert len(colors) == len(set(colors))


def test_coverage_track_rendered_line_colors_are_not_black(fa):
    fig, axes = _render(CoverageTrack(fa, coverage_type=("midpoint", "summed_endpoints", "fragment")))
    lines = _data_lines(axes[0])
    assert len(lines) == 3
    for line in lines:
        assert mcolors.to_rgb(line.get_color()) != (0.0, 0.0, 0.0)


def test_vline_default_color_is_not_black():
    assert mcolors.to_rgb(VLine(0).color) != (0.0, 0.0, 0.0)


def test_peak_track_default_color_is_not_black():
    assert mcolors.to_rgb(PeakTrack.color) != (0.0, 0.0, 0.0)


# --- smooth1d -----------------------------------------------------------------


def test_smooth1d_none_returns_input_unchanged():
    arr = [1, 2, 3]
    assert smooth1d(arr, None) == arr


# --- CoverageTrack input -----------------------------------------------------


def test_coverage_track_accepts_1d_array():
    cov = np.arange(REGION_LEN, dtype=float)
    fig, axes = _render(CoverageTrack(cov, smooth_window=None, name="arr"))
    (line,) = _data_lines(axes[0])
    np.testing.assert_array_equal(line.get_ydata(), cov)
    np.testing.assert_array_equal(line.get_xdata(), np.arange(REGION_LEN))


def test_build_coverage_uses_fraction_argument_not_self_fraction(fa):
    # self.fraction stays unset; the call below must honor the explicit
    # `fraction` argument rather than reading `self.fraction`.
    track = CoverageTrack(fa)
    cov = track._build_coverage(strand=None, fraction="small", coverage_type="midpoint")
    expected = fa.subset_fragment_lengths(0, 125).get_midpoint_coverage_array()
    np.testing.assert_array_equal(cov, expected)


def test_coverage_track_array_refuses_strand_or_fraction():
    cov = np.ones(REGION_LEN)
    with pytest.raises(ValueError, match="1-D"):
        _render(CoverageTrack(cov, strand="+"))
    with pytest.raises(ValueError, match="1-D"):
        _render(CoverageTrack(cov, fraction=(40, 80)))


def test_coverage_track_array_refuses_bootstrap():
    density = np.full(REGION_LEN, 1.0 / REGION_LEN)
    with pytest.raises(ValueError, match="n_boot_coverage needs a fragment array"):
        _render(CoverageTrack(density, n_boot_coverage=5))


def test_coverage_track_array_must_be_1d():
    with pytest.raises(ValueError, match="must be 1-D"):
        _render(CoverageTrack(np.ones((2, REGION_LEN)), region=_region()))


def test_coverage_track_array_length_must_match_region():
    with pytest.raises(ValueError, match="!= region length"):
        _render(CoverageTrack(np.ones(REGION_LEN - 1), region=_region()))


def _region():
    from fragmentomics_tools.region import Region

    return Region("chr1", 1000, 1000 + REGION_LEN)


def test_coverage_track_does_not_deep_copy_fragment_array(fa, monkeypatch):
    def _no_deepcopy(memo):
        raise AssertionError("fragment array deep-copied")

    monkeypatch.setattr(fa, "__deepcopy__", _no_deepcopy, raising=False)
    with pytest.raises(AssertionError, match="deep-copied"):
        copy.deepcopy(fa)
    _render(CoverageTrack(fa, strand="+", fraction=(40, 80)))
    _render(CoverageDifferenceTrack(fa))


# --- bootstrap ---------------------------------------------------------------


def test_coverage_track_default_draws_one_line(fa):
    assert CoverageTrack(fa).n_boot_coverage == 0
    fig, axes = _render(CoverageTrack(fa))
    assert len(_data_lines(axes[0])) == 1


def test_bootstrap_reproducible_with_seed(fa):
    def ys(seed):
        fig, axes = _render(CoverageTrack(fa, n_boot_coverage=4, seed=seed))
        return [l.get_ydata().copy() for l in _data_lines(axes[0])]

    a, b, c = ys(7), ys(7), ys(8)
    assert len(a) == 5
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert any(not np.array_equal(x, y) for x, y in zip(a[1:], c[1:]))


# --- Tracks.plot axes options --------------------------------------------------


def test_default_tick_labels_are_integers(fa):
    fig, axes = _render(CoverageTrack(fa))
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert labels and all(lab.lstrip("-").replace(",", "").isdigit() for lab in labels)


def test_pseudo_region_tick_labels_are_integers():
    fig, axes = _render(VectorTrack(np.ones(REGION_LEN)))
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert labels[0] == "-100" and labels[-1] == "100"


def test_x_origin_and_xticks():
    fig, axes = _render(
        VectorTrack(np.ones(REGION_LEN)), x_origin=REGION_LEN // 2, xticks=[-50, 0, 50]
    )
    ax = axes[0]
    np.testing.assert_array_equal(ax.get_xticks(), [50, 100, 150])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["-50", "0", "50"]


def test_xticks_outside_region_are_dropped():
    fig, axes = _render(
        VectorTrack(np.ones(REGION_LEN)), x_origin=REGION_LEN // 2, xticks=[-1000, -50, 0, 50, 1000]
    )
    ax = axes[0]
    np.testing.assert_array_equal(ax.get_xticks(), [50, 100, 150])
    lo, hi = ax.get_xlim()
    assert lo >= -0.1 * REGION_LEN and hi <= 1.1 * REGION_LEN


def test_vline_at_x_origin_sits_on_tick_zero(fa):
    fig, axes = _render(CoverageTrack(fa), x_origin=1123, vlines=[VLine(1123)])
    ax = axes[0]
    (line,) = _vlines_at(ax, 1123)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert ax.get_xticks()[labels.index("0")] == line.get_xdata()[0]


def test_x_origin_without_xticks_puts_a_tick_at_origin(fa):
    fig, axes = _render(CoverageTrack(fa), x_origin=1100)
    ax = axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert "0" in labels
    assert ax.get_xticks()[labels.index("0")] == 1100
    assert all(lab.lstrip("-").replace(",", "").isdigit() for lab in labels)


def test_xlabel_and_ylabel(fa):
    tracks = Tracks([CoverageTrack(fa), CoverageTrack(fa)])
    fig, axes = tracks.plot(xlabel="Distance (bp)", ylabel="midpoints")
    assert axes[-1].get_xlabel() == "Distance (bp)"
    assert axes[0].get_xlabel() == ""
    assert [ax.get_ylabel() for ax in axes] == ["midpoints", "midpoints"]


def test_default_xlabel_is_contig(fa):
    fig, axes = _render(CoverageTrack(fa))
    assert axes[-1].get_xlabel() == "chr1"


def test_suptitle_sits_just_above_top_axis(fa):
    tracks = Tracks([CoverageTrack(fa, name="cov")] * 4)
    fig, axes = tracks.plot(title="T")
    fig.canvas.draw()
    sup = fig._suptitle
    sup_bottom = sup.get_window_extent().y0 / fig.bbox.height
    title_top = axes[0].title.get_window_extent().y1 / fig.bbox.height
    assert sup_bottom >= title_top
    assert sup_bottom - title_top < 0.05


# --- VLine -------------------------------------------------------------------


def _vlines_at(ax, x):
    return [
        l for l in ax.get_lines()
        if len(l.get_xdata()) == 2 and all(v == x for v in l.get_xdata())
    ]


def test_track_vline_drawn_once_with_all_fields():
    vl = VLine(50, color="#ff0000", alpha=0.5, linestyle=":", linewidth=3)
    fig, axes = _render(VectorTrack(np.ones(REGION_LEN), vlines=[vl]))
    (line,) = _vlines_at(axes[0], 50)
    assert line.get_linewidth() == 3
    assert line.get_alpha() == 0.5
    assert line.get_linestyle() == ":"
    assert mcolors.to_hex(line.get_color()) == "#ff0000"


def test_overlaid_vline_drawn_once():
    vl = VLine(50, linewidth=2)
    a = VectorTrack(np.ones(REGION_LEN), vlines=[vl])
    b = VectorTrack(np.zeros(REGION_LEN))
    fig, axes = _render(OverlaidTracks([a, b]))
    assert len(_vlines_at(axes[0], 50)) == 1


def test_tracks_plot_vline_drawn_once_per_axis():
    vl = VLine(50, linewidth=2)
    fig, axes = _render(VectorTrack(np.ones(REGION_LEN)), vlines=[vl])
    (line,) = _vlines_at(axes[0], 50)
    assert line.get_linewidth() == 2


# --- legend ------------------------------------------------------------------


def test_legend_label_is_name_by_default(fa):
    fig, axes = _render(CoverageTrack(fa, name="coding", smooth_window=20))
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == ["coding"]


def test_legend_suffix_optional(fa):
    fig, axes = _render(
        CoverageTrack(fa, name="coding", smooth_window=20, legend_suffix=True)
    )
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [
        "coding | midpoint coverage | (20 sm win)"
    ]


def test_unnamed_track_legend_names_coverage_type(fa):
    fig, axes = _render(CoverageTrack(fa, coverage_type=("midpoint", "fragment")))
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [
        "midpoint coverage",
        "fragment coverage",
    ]
