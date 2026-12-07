"""Fragment-array equality ignores fragment order and never mutates."""

import numpy as np
import pytest

from fragmentomics_tools.fragment_array import RegionFragmentArray
from fragmentomics_tools.fragment_array.fragment_array import FragmentArray
from fragmentomics_tools.region import Region


def _fa(starts, stops, weights):
    return FragmentArray(starts, stops, 100, 511, weights=weights)


def _rfa(starts, stops, weights):
    return RegionFragmentArray(
        starts, stops, Region("chr1", 0, 100), 511, weights=weights
    )


@pytest.mark.parametrize("make", [_fa, _rfa])
def test_eq_ignores_fragment_order(make):
    a = make([1, 5, 9], [20, 30, 40], [1.0, 2.0, 3.0])
    b = make([9, 1, 5], [40, 20, 30], [3.0, 1.0, 2.0])
    assert bool(a == b)
    assert bool(b == a)


def test_eq_ignores_order_of_fragments_differing_only_by_strand():
    a = FragmentArray([1, 1], [20, 20], 100, 511, fragment_strands=["+", "-"])
    b = FragmentArray([1, 1], [20, 20], 100, 511, fragment_strands=["-", "+"])
    assert bool(a == b)


@pytest.mark.parametrize(
    "field, values",
    [("num_cpgs", [0, 1]), ("fragment_strands", ["+", "-"])],
)
def test_eq_weights_within_tolerance_do_not_decide_order(field, values):
    """Weights within allclose tolerance, in opposite order, on fragments
    that differ in an exactly-compared field: the arrays are equal."""
    a = FragmentArray([1, 1], [20, 20], 100, 511,
                      weights=[1.0, 1.0 + 1e-5], **{field: values})
    b = FragmentArray([1, 1], [20, 20], 100, 511,
                      weights=[1.0 + 1e-5, 1.0], **{field: values})
    assert bool(a == b)
    assert bool(b == a)


@pytest.mark.parametrize("make", [_fa, _rfa])
def test_eq_detects_one_changed_fragment(make):
    a = make([1, 5, 9], [20, 30, 40], [1.0, 2.0, 3.0])
    b = make([9, 1, 5], [40, 20, 31], [3.0, 1.0, 2.0])
    assert not bool(a == b)


@pytest.mark.parametrize("make", [_fa, _rfa])
def test_eq_does_not_mutate_operands(make):
    a = make([9, 1, 5], [40, 20, 30], [3.0, 1.0, 2.0])
    b = make([1, 5, 9], [20, 30, 40], [1.0, 2.0, 3.0])
    a_starts, b_starts = a.starts_0.copy(), b.starts_0.copy()
    a == b
    np.testing.assert_array_equal(a.starts_0, a_starts)
    np.testing.assert_array_equal(b.starts_0, b_starts)
