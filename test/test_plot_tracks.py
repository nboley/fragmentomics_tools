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
    StrandSplitCoverageTrack,
    Tracks,
    VectorTrack,
    VLine,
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
