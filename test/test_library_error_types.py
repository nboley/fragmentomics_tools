"""Caller-triggerable errors raise their intended types and messages."""

import pytest

from fragmentomics_tools.contig import CONTIG_LENGTHS
from fragmentomics_tools.fragment_array.fragment_array import FragmentArray
from fragmentomics_tools.region import OutOfBoundsError, Region


# Region strand shifts


@pytest.mark.parametrize("method", ["five_prime_shift", "three_prime_shift"])
def test_prime_shift_on_strandless_region_raises_type_error(method):
    region = Region("chr1", 100, 200)
    with pytest.raises(TypeError, match="strand set"):
        getattr(region, method)(10)


@pytest.mark.parametrize(
    "method, strand, expected",
    [
        ("five_prime_shift", "+", (90, 200)),
        ("five_prime_shift", "-", (100, 210)),
        ("three_prime_shift", "+", (100, 190)),
        ("three_prime_shift", "-", (110, 200)),
    ],
)
def test_prime_shift_on_stranded_region(method, strand, expected):
    region = Region("chr1", 100, 200, strand)
    rv = getattr(region, method)(-10)
    assert (rv.start, rv.stop) == expected


# Region.resize past a contig end


@pytest.mark.parametrize("ref", ["hg38", "hg19"])
def test_resize_past_contig_end_raises_out_of_bounds(ref):
    chrom_len = CONTIG_LENGTHS[ref]["chr1"]
    region = Region("chr1", chrom_len - 100, chrom_len - 50, ref=ref)
    with pytest.raises(OutOfBoundsError, match=f"chrom length is '{chrom_len}'"):
        region.resize(1000)


# FragmentArray.__add__ mismatch message


def test_add_max_frag_len_mismatch_message():
    a = FragmentArray([1, 2], [5, 6], 100, 500)
    b = FragmentArray([1, 2], [5, 6], 100, 511)
    with pytest.raises(
        ValueError, match="Max fragment length mismatch: 500 != 511"
    ):
        a + b


def test_add_shape_mismatch_message():
    a = FragmentArray([1, 2], [5, 6], 100, 500)
    b = FragmentArray([1, 2], [5, 6], 200, 500)
    with pytest.raises(ValueError, match=r"shape mismatch"):
        a + b
