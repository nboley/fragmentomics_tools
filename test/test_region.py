import numpy
import pytest
import pysam

from typing import List, Optional

from fragmentomics_tools.util.liftover import RegionLiftOver
from fragmentomics_tools.region import Region
from fragmentomics_tools.contig import get_reference_path


@pytest.mark.parametrize(
    "start, stop, strand, resizes, flips",
    [
        # Odd length, even resize go smaller first
        (
            1,
            6,
            "+",
            [None, 2, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Even length, even resize go smaller first
        (
            1,
            7,
            "+",
            [None, 2, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            1,
            7,
            "+",
            [None, 2, None, 6],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Even length, odd resize go smaller first
        (
            1,
            7,
            "+",
            [None, 3, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Odd length, odd resize go smaller first
        (
            1,
            6,
            "+",
            [None, 3, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            1,
            6,
            "+",
            [None, 3, None, 5],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Odd length, even resize go bigger first
        (
            5,
            10,
            "+",
            [None, 8, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Even length, even resize go bigger first
        (
            5,
            11,
            "+",
            [None, 8, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            5,
            11,
            "+",
            [None, 8, None, 6],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Even length, odd resize go bigger first
        (
            5,
            11,
            "+",
            [None, 9, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Odd length, odd resize go bigger first
        (
            5,
            10,
            "+",
            [None, 9, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            5,
            10,
            "+",
            [None, 9, None, 5],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Odd length, even resize go smaller first
        (
            2,
            7,
            "+",
            [None, 2, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Even length, even resize go smaller first
        (
            2,
            8,
            "+",
            [None, 2, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            2,
            8,
            "+",
            [None, 2, None, 6],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Even length, odd resize go smaller first
        (
            2,
            8,
            "+",
            [None, 3, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Odd length, odd resize go smaller first
        (
            2,
            7,
            "+",
            [None, 3, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            2,
            7,
            "+",
            [None, 3, None, 5],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Odd length, even resize go bigger first
        (
            6,
            11,
            "+",
            [None, 8, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Even length, even resize go bigger first
        (
            6,
            12,
            "+",
            [None, 8, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            6,
            12,
            "+",
            [None, 8, None, 6],
            [True, False, True, False],
        ),  # flip resize flip resize
        # Even length, odd resize go bigger first
        (
            6,
            12,
            "+",
            [None, 9, 6, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        # A parity-changing resize on each strand is not an identity under
        # D14; pinned in test_region_resize_flip_round_trip_is_not_identity.
        # Odd length, odd resize go bigger first
        (
            6,
            11,
            "+",
            [None, 9, 5, None],
            [True, False, False, True],
        ),  # flip resize resize flip
        (
            6,
            11,
            "+",
            [None, 9, None, 5],
            [True, False, True, False],
        ),  # flip resize flip resize
        # "-" starts. Both resizes happen on one strand, so the
        # parity round trip is an identity. Hand check of the first row:
        # flip to "+"; resize 2 (odd->even): mid 1+2=3, start 3-1=2 -> 2-4;
        # resize 5 (even->odd, "+"): mid 2+1=3, start 3-2=1 -> 1-6; flip.
        (1, 6, "-", [None, 2, 5, None], [True, False, False, True]),
        (1, 7, "-", [None, 3, 6, None], [True, False, False, True]),
        # No flip, on "-": resize 2 (odd->even): mid 3, start 3-1+1=3 -> 3-5;
        # resize 5 (even->odd): mid 3+1=4, start 4-2-1=1 -> 1-6.
        (1, 6, "-", [2, 5], [False, False]),
    ],
)
def test_region_resize_identity(
    start: int, stop: int, strand: str, resizes: List[Optional[int]], flips: List[bool]
):
    assert len(resizes) == len(flips)
    region = Region("NA", start, stop, strand)
    r_mu = region
    for i, (r, fl) in enumerate(zip(resizes, flips)):
        assert (
            r is None or not fl
        ), "One of r needs to be None or fl needs to be False so we have ordering"
        if r is not None:
            r_mu = r_mu.resize(r)
        elif fl:
            r_mu = r_mu.flip_strand()
        else:
            raise ValueError(
                f"ERROR: index {i} has None in both resizes and flips, or nothing: {resizes}, {flips}"
            )
        if i == 0:
            assert (
                r_mu != region
            )  # at least one change needs to happen which breaks equality
    assert r_mu == region  # make sure we have indeed perturbed the region


@pytest.mark.parametrize(
    "start, stop, first_size, expected",
    [
        # flip to "-", resize to first_size, flip to "+", resize back.
        # D14 puts a parity-changing extra base on the 3' side, and 3' is
        # opposite on the two strands, so the round trip moves the region
        # one base: right for an odd length, left for an even one.
        # Hand computation (mid = start + L // 2):
        (1, 6, 2, (2, 7)),    # "-" 5->2: mid 3, 3-1+1=3 -> 3-5;  "+" 2->5: mid 4, 4-2=2
        (1, 7, 3, (0, 6)),    # "-" 6->3: mid 4, 4-1-1=2 -> 2-5;  "+" 3->6: mid 3, 3-3=0
        (5, 10, 8, (6, 11)),  # "-" 5->8: mid 7, 7-4+1=4 -> 4-12; "+" 8->5: mid 8, 8-2=6
        (5, 11, 9, (4, 10)),  # "-" 6->9: mid 8, 8-4-1=3 -> 3-12; "+" 9->6: mid 7, 7-3=4
        (2, 7, 2, (3, 8)),    # "-" 5->2: mid 4, 4-1+1=4 -> 4-6;  "+" 2->5: mid 5, 5-2=3
        (2, 8, 3, (1, 7)),    # "-" 6->3: mid 5, 5-1-1=3 -> 3-6;  "+" 3->6: mid 4, 4-3=1
        (6, 11, 8, (7, 12)),  # "-" 5->8: mid 8, 8-4+1=5 -> 5-13; "+" 8->5: mid 9, 9-2=7
        (6, 12, 9, (5, 11)),  # "-" 6->9: mid 9, 9-4-1=4 -> 4-13; "+" 9->6: mid 8, 8-3=5
    ],
)
def test_region_resize_flip_round_trip_is_not_identity(start, stop, first_size, expected):
    region = Region("NA", start, stop, "+")
    r = region.flip_strand().resize(first_size).flip_strand().resize(stop - start)
    assert (r.start, r.stop, r.strand) == (*expected, "+")
    assert r != region


def test_region_resize():
    r = Region("chr1", 1000, 1100)
    assert r.length == 100

    # test that resizing works for even re-sizes with no strand
    r2 = r.resize(500)
    assert r2.length == 500
    assert r2.midpoint == r.midpoint, f"{r2.midpoint} VS {r.midpoint}"

    # test that a resize that is too big raises and error
    try:
        r.resize(5000)
    except ValueError:
        pass
    else:
        assert False, "Resize should be impossible"

    # Absolute pins for resize(E) of Region("chr1", 1000, 1000+L, strand).
    # Same parity: the midpoint is preserved, so the result is forced.
    # Differing parity: the midpoint falls between bases, so the side that
    # takes the extra base is a CONVENTION (owner ruling D14), not derivable.
    # The convention: L even, E odd puts the extra base on the 3' side;
    # L odd, E even puts it on the 5' side; strandless follows "+". Any
    # RC-symmetric rule would also line up motifs, so only these pins
    # distinguish this convention from another one.
    # Cannot reach: lengths other than 100/101 (covered by the
    # scalar/vector differential test below, relative only).
    expected = {
        (100, 500): {"+": (800, 1300), "-": (800, 1300), None: (800, 1300)},
        (100, 501): {"+": (800, 1301), "-": (799, 1300), None: (800, 1301)},
        (101, 500): {"+": (800, 1300), "-": (801, 1301), None: (800, 1300)},
        (101, 501): {"+": (800, 1301), "-": (800, 1301), None: (800, 1301)},
    }
    for (length, resize_size), by_strand in expected.items():
        for strand, (start, stop) in by_strand.items():
            r = Region("chr1", 1000, 1000 + length, strand)
            r2 = r.resize(resize_size)
            assert r2.length == resize_size
            assert (r2.start, r2.stop) == (start, stop), (length, resize_size, strand)


def test_get_resize_starts_matches_scalar():
    # Differential test: get_resize_start (if/elif) and get_resize_starts
    # (mask arithmetic) are independent implementations; neither calls the
    # other. Cannot reach: a shared wrong convention in both (pinned
    # absolutely by test_region_resize instead).
    lengths = numpy.arange(60, 100)
    sizes = numpy.arange(100, 140)
    L, E = (a.ravel() for a in numpy.meshgrid(lengths, sizes))
    start = numpy.full(L.shape, 1000)
    for strand in ("+", "-", None):
        strands = numpy.array([strand] * len(L), dtype=object)
        got = Region.get_resize_starts(start.copy(), L, E, strands)
        want = [Region.get_resize_start(1000, int(l), int(e), strand)
                for l, e in zip(L, E)]
        numpy.testing.assert_array_equal(got, want)


def test_get_resize_starts_accepts_list_and_tuple():
    # Covers the staticmethod's own list normalisation, independent of
    # resize_regions' copy. Cannot reach: other non-array sequence types.
    start = numpy.array([1000, 1000])
    cur = numpy.array([100, 101])
    strand = numpy.array(["-", "-"], dtype=object)
    for seq in ([501, 500], (501, 500)):
        got = Region.get_resize_starts(start.copy(), cur, seq, strand)
        numpy.testing.assert_array_equal(got, [799, 801])


def test_convert_region_returns_none():
    lo = RegionLiftOver("hg19", "hg38")
    r = Region("chr1", 1000, 1100, ref="hg19")
    assert r.convert_region(lo) is None


def test_convert_region_succeeds():
    lo = RegionLiftOver("hg19", "hg38")
    r = Region("chr1", 100000, 100100, ref="hg19")
    converted = r.convert_region(lo)
    assert str(converted) == str(r)
    # str() omits the ref; only liftover changes it.
    assert converted.ref == "hg38"
    assert (converted.chrom, converted.start, converted.stop) == ("chr1", 100000, 100100)


def test_convert_region_fails_ref_mismatch():
    lo = RegionLiftOver("hg38", "hg19")
    r = Region("chr1", 1000, 1100, ref="hg19")
    with pytest.raises(ValueError):
        assert r.convert_region(lo)


def test_convert_region_fails_chrom_length():
    lo = RegionLiftOver("hg19", "hg38")
    orig_r = Region("chr4", 44974182, 54978782, ref="hg19")
    r = orig_r.liftover(lo)
    assert r is None


def test_get_one_hot_encoded_sequence():
    region = Region("chr11", 106022048, 106023072, ref="hg38")
    with pysam.FastaFile(get_reference_path(region.ref)) as fasta:
        sequence = region.get_one_hot_encoded_sequence(fasta)

        assert (
            sequence.shape[1] == region.length
        ), "sequence and region must have the same length"
        assert set(numpy.unique(sequence)) == {
            0,
            1,
        }, "output must be a one-hot encoding"
        assert (
            sequence.sum(axis=0) == 1
        ).all(), "Only one base must be on at each locus."
        assert (
            numpy.array(
                [
                    "acgt".index(c)
                    for c in "cctagagatccgcttgctgcgctgttccaactgattggggcactggccgc".replace(
                        " ", ""
                    )
                ]
            )
            == region.resize(50).get_one_hot_encoded_sequence(fasta).argmax(axis=0)
        ).all(), (
            "computed sequence does not match the fetched sequence from UCSC Genome Browser"
            "http://genome.ucsc.edu/cgi-bin/das/hg38/dna?segment=chr11:106022536,106022585"
        )


def test_get_subregion_from_jitter_and_strand():
    contig = "chr1"
    start = 100000
    stop = 120000
    center = (start + stop) // 2
    region = Region(contig, start, stop, ref="hg38")

    for output_size in [1000, 2000, 5000, 10000]:
        for jitter in [1000, 100, 50, 0, -50, -100, -1000]:
            for strand in [None, "+", "-"]:
                assert region.get_subregion_from_jitter_and_strand(
                    output_size, jitter, strand
                ) == Region(
                    contig,
                    center + jitter - (output_size // 2),
                    center + jitter + (output_size // 2),
                    strand,
                )

    # Odd output_size from an even-length region: the extra base
    # goes on the 3' side (D14), which is the left for "-". L = 20000,
    # midpoint 110000, 1001 // 2 = 500.
    #   "+" / None: start 110000 - 500     = 109500, stop 110501
    #   "-":        start 110000 - 500 - 1 = 109499, stop 110500
    for jitter in [0, 50, -50]:
        for strand, (lo, hi) in {
            None: (109500, 110501), "+": (109500, 110501), "-": (109499, 110500),
        }.items():
            assert region.get_subregion_from_jitter_and_strand(
                1001, jitter, strand
            ) == Region(contig, lo + jitter, hi + jitter, strand, ref="hg38")
