"""`PositionalAnnotation` protocol and `RegionFragmentArray`'s conformance.

Phase 4a-ii of the dataframe layering refactor: layer 2 discovers values
satisfying the protocol and calls `on_resize`. How the geometry entry points
apply it is tested in `test_region_dataframe_ops.py`; the frozen real-data
reference lives in `test_orientation_real_data.py`. These tests need no
data.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fragmentomics_tools.annotation import PositionalAnnotation
from fragmentomics_tools.fragment_array.fragment_array import (
    FragmentArray,
    RegionFragmentArray,
)
from fragmentomics_tools.region import Region

REPO = Path(__file__).resolve().parent.parent


def _rfa(strand=None):
    region = Region("chr1", 1000, 1100, strand, ref="hg38")
    starts = np.array([0, 5, 20, 40, 60, 90])
    stops = np.array([30, 50, 70, 95, 99, 100])
    return RegionFragmentArray(
        starts, stops, region, max_frag_len=100,
        fragment_strands=np.array(["+", "-", "+", "-", "+", "-"]),
        weights=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
    )


def _fields(rfa):
    return (
        rfa.starts_0.tolist(), rfa.stops_0.tolist(),
        rfa.fragment_strands.tolist(), rfa.weights.tolist(),
        rfa.is_flipped, rfa.max_frag_len,
        (rfa.region.chrom, rfa.region.start, rfa.region.stop, rfa.region.strand),
    )


class TestDiscovery:
    """The discovery rule: `isinstance(value, PositionalAnnotation)`."""

    @pytest.mark.parametrize("strand", [None, "+", "-"])
    def test_region_fragment_array_satisfies_protocol(self, strand):
        assert isinstance(_rfa(strand), PositionalAnnotation)

    def test_can_widen_is_false_on_the_class(self):
        # Rule 2 reads it before any row is touched, so it must be a class
        # attribute, not something set per instance. A fragment array can
        # only narrow, so it cannot widen.
        assert RegionFragmentArray.can_widen is False
        assert "can_widen" in vars(RegionFragmentArray)
        assert not hasattr(RegionFragmentArray, "shrink_only")

    def test_unpositioned_fragment_array_does_not_satisfy_protocol(self):
        # A FragmentArray has no region, so it cannot follow one.
        fa = FragmentArray(np.array([0, 5]), np.array([10, 20]), 100, 50)
        assert not isinstance(fa, PositionalAnnotation)

    @pytest.mark.parametrize(
        "value",
        [None, 1.5, "chr1", np.arange(4), [1, 2], {"a": 1},
         Region("chr1", 0, 10, ref="hg38")],
        ids=lambda v: type(v).__name__,
    )
    def test_ordinary_column_values_do_not_satisfy_protocol(self, value):
        assert not isinstance(value, PositionalAnnotation)

    def test_both_members_are_required(self):
        class OnlyHook:
            def on_resize(self, region):
                return self

        class OnlyFlag:
            can_widen = True

        class Both(OnlyHook):
            can_widen = False

        assert not isinstance(OnlyHook(), PositionalAnnotation)
        assert not isinstance(OnlyFlag(), PositionalAnnotation)
        assert isinstance(Both(), PositionalAnnotation)

    def test_issubclass_is_refused(self):
        # A protocol with a non-method member cannot be used with issubclass.
        # Pinned so 4a-ii's discovery uses isinstance on values, as designed.
        with pytest.raises(TypeError):
            issubclass(RegionFragmentArray, PositionalAnnotation)

    def test_annotation_module_is_layer_2_importable(self):
        # Layer 2 must import the protocol without the fragment-array stack.
        code = (
            "import sys, fragmentomics_tools.annotation\n"
            "heavy = [m for m in ('pysam', 'h5py', 'torch', 'pybedtools',\n"
            "    'fragmentomics_tools.fragment_array',\n"
            "    'fragmentomics_tools.dataframe') if m in sys.modules]\n"
            "print(heavy)\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=REPO,
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, r.stderr
        # `fragmentomics_tools/__init__.py` may import heavy modules itself;
        # what matters is that annotation.py adds nothing beyond the package.
        r0 = subprocess.run(
            [sys.executable, "-c", code.replace(".annotation", "")], cwd=REPO,
            capture_output=True, text=True, timeout=120,
        )
        assert r0.returncode == 0, r0.stderr
        assert r.stdout == r0.stdout


class TestOnResize:
    @pytest.mark.parametrize("strand", [None, "+", "-"])
    @pytest.mark.parametrize("bounds", [(1000, 1100), (1010, 1100), (1000, 1080), (1025, 1075)])
    def test_on_resize_equals_subset_by_region(self, strand, bounds):
        rfa = _rfa(strand)
        new = Region("chr1", *bounds, ref="hg38")
        assert _fields(rfa.on_resize(new)) == _fields(rfa.subset_by_region(new))

    def test_on_resize_narrows_to_the_new_region(self):
        rfa = _rfa("-")
        out = rfa.on_resize(Region("chr1", 1010, 1080, ref="hg38"))
        assert (out.region.start, out.region.stop) == (1010, 1080)
        # Strand survives an intersection with a strandless new region.
        assert out.region.strand == "-"
        # Fragments OVERLAPPING [10, 80) survive (see `valid_idxs`), rebased
        # by 10 and not clipped; only (90, 100) lies wholly outside.
        assert out.starts_0.tolist() == [-10, -5, 10, 30, 50]
        assert out.stops_0.tolist() == [20, 40, 60, 85, 89]
        assert out.weights.tolist() == [0.5, 1.0, 1.5, 2.0, 2.5]
        assert out.fragment_strands.tolist() == ["+", "-", "+", "-", "+"]
        assert out.is_flipped is False

    def test_on_resize_does_not_mutate_self(self):
        rfa = _rfa("+")
        before = _fields(rfa)
        out = rfa.on_resize(Region("chr1", 1025, 1075, ref="hg38"))
        assert out is not rfa
        assert _fields(rfa) == before

    def test_result_still_satisfies_protocol(self):
        out = _rfa().on_resize(Region("chr1", 1025, 1075, ref="hg38"))
        assert isinstance(out, PositionalAnnotation)

    @pytest.mark.parametrize("bounds,match", [
        ((990, 1100), "left trim -10"),
        ((1000, 1110), "right trim -10"),
        ((990, 1110), "left trim -10"),
    ])
    def test_widening_is_refused(self, bounds, match):
        """can_widen=False: widening cannot be served from memory, so it is
        a ValueError naming the offending trim, never a clamp."""
        rfa = _rfa()
        before = _fields(rfa)
        with pytest.raises(ValueError, match=match):
            rfa.on_resize(Region("chr1", *bounds, ref="hg38"))
        assert _fields(rfa) == before

    def test_disjoint_region_is_refused(self):
        with pytest.raises(ValueError) as e:
            _rfa().on_resize(Region("chr1", 2000, 2100, ref="hg38"))
        # The message interpolates both regions rather than printing braces.
        msg = str(e.value)
        assert "2000" in msg and "2100" in msg
        assert "1000" in msg and "1100" in msg
        assert "{" not in msg

    def test_widening_refusal_survives_python_O(self):
        # Under -O a bare assert vanished and 990-1100 returned the
        # unchanged 1000-1100 array.
        code = (
            "import numpy as np\n"
            "from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray\n"
            "from fragmentomics_tools.region import Region\n"
            "r = RegionFragmentArray(np.array([0, 60]), np.array([30, 99]),\n"
            "    Region('chr1', 1000, 1100, ref='hg38'), max_frag_len=100)\n"
            "for b in [(990, 1100), (1000, 1110)]:\n"
            "    try:\n"
            "        r.subset_by_region(Region('chr1', *b, ref='hg38'))\n"
            "    except ValueError as e:\n"
            "        print('REFUSED', 'trim -10' in str(e))\n"
            "    else:\n"
            "        print('RETURNED')\n"
        )
        r = subprocess.run(
            [sys.executable, "-O", "-c", code], cwd=REPO,
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.split("\n")[:2] == ["REFUSED True", "REFUSED True"]


class TestSubsetStrand:
    """`subset_by_region` strand rules: a strandless array takes the
    subregion's strand, as metadata only; a same strand is kept; a `+`/`-`
    flip raises."""

    @pytest.mark.parametrize("strand", ["+", "-"])
    def test_strandless_array_takes_subregion_strand_full_span(self, strand):
        rfa = _rfa(None)
        out = rfa.subset_by_region(Region("chr1", 1000, 1100, strand, ref="hg38"))
        assert out.region.strand == strand
        assert out.is_flipped is False
        assert out.starts_0.tolist() == [0, 5, 20, 40, 60, 90]
        assert out.stops_0.tolist() == [30, 50, 70, 95, 99, 100]
        assert out.fragment_strands.tolist() == ["+", "-", "+", "-", "+", "-"]

    @pytest.mark.parametrize("strand", ["+", "-"])
    @pytest.mark.parametrize("bounds", [(1010, 1100), (1025, 1075)])
    def test_strand_adoption_leaves_data_unchanged(self, strand, bounds):
        rfa = _rfa(None)
        plain = rfa.subset_by_region(Region("chr1", *bounds, ref="hg38"))
        stranded = rfa.subset_by_region(Region("chr1", *bounds, strand, ref="hg38"))
        assert plain.region.strand is None
        assert stranded.region.strand == strand
        assert stranded.is_flipped is False
        assert _fields(stranded)[:-1] == _fields(plain)[:-1]
        assert (stranded.region.start, stranded.region.stop) == bounds

    @pytest.mark.parametrize("strand", ["+", "-"])
    def test_same_strand_is_kept(self, strand):
        out = _rfa(strand).subset_by_region(
            Region("chr1", 1010, 1080, strand, ref="hg38"))
        assert out.region.strand == strand
        assert out.is_flipped is False

    @pytest.mark.parametrize("strand", ["+", "-"])
    def test_stranded_array_keeps_strand_on_strandless_subregion(self, strand):
        out = _rfa(strand).subset_by_region(Region("chr1", 1010, 1080, ref="hg38"))
        assert out.region.strand == strand

    @pytest.mark.parametrize("own, other", [("+", "-"), ("-", "+")])
    def test_opposite_strand_raises(self, own, other):
        with pytest.raises(ValueError, match="ensure that strands match"):
            _rfa(own).subset_by_region(Region("chr1", 1010, 1080, other, ref="hg38"))


class TestFlippedInputIsRefused:
    """Owner ruling (Phase 4a-i, P1): `subset_by_region` refuses
    `is_flipped=True`. Its trims are genomic but `truncate` applies them in
    local data order, so a flipped array was silently cut from the wrong
    ends. Only the refusal is pinned; the arithmetic is deliberately unfixed.
    """

    @staticmethod
    def _flipped(strand):
        rfa = _rfa(strand).reverse_strand()
        assert rfa.is_flipped is True
        return rfa

    @pytest.mark.parametrize("strand", [None, "+", "-"])
    @pytest.mark.parametrize("bounds", [(1000, 1100), (1010, 1080)])
    @pytest.mark.parametrize("method", ["subset_by_region", "on_resize"])
    def test_flipped_array_raises_value_error(self, strand, bounds, method):
        rfa = self._flipped(strand)
        before = _fields(rfa)
        with pytest.raises(ValueError, match="is_flipped=True"):
            getattr(rfa, method)(Region("chr1", *bounds, ref="hg38"))
        assert _fields(rfa) == before

    def test_oriented_minus_strand_array_raises(self):
        # The consumer-layer entry point, not just a raw reverse_strand().
        rfa = _rfa("-").make_data_direction_match_strand()
        assert rfa.is_flipped is True
        with pytest.raises(ValueError, match="is_flipped=True"):
            rfa.on_resize(Region("chr1", 1010, 1080, ref="hg38"))

    def test_refusal_survives_python_O(self):
        code = (
            "import numpy as np\n"
            "from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray\n"
            "from fragmentomics_tools.region import Region\n"
            "r = RegionFragmentArray(np.array([0, 60]), np.array([30, 99]),\n"
            "    Region('chr1', 1000, 1100, '-', ref='hg38'), max_frag_len=100).reverse_strand()\n"
            "try:\n"
            "    r.on_resize(Region('chr1', 1010, 1080, ref='hg38'))\n"
            "except ValueError as e:\n"
            "    print('REFUSED', 'is_flipped=True' in str(e))\n"
            "else:\n"
            "    print('RETURNED')\n"
        )
        r = subprocess.run(
            [sys.executable, "-O", "-c", code], cwd=REPO,
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "REFUSED True"


class TestRefusalCrossesProcessBoundaries:
    """`AnnotationCannotFollowError` must survive pickling. Unpickling calls
    ``cls(*args)``; when that failed, a refusal raised in a `parallel_apply`
    worker surfaced as `BrokenProcessPool`, and a plain `multiprocessing.Pool`
    hung."""

    def test_pickle_round_trip_keeps_type_message_and_fields(self):
        import pickle

        from fragmentomics_tools.annotation import AnnotationCannotFollowError
        e = AnnotationCannotFollowError("fragment_array", "resize_regions", "why")
        back = pickle.loads(pickle.dumps(e))
        assert type(back) is AnnotationCannotFollowError
        assert str(back) == str(e)
        assert (back.column, back.method, back.detail) == (
            "fragment_array", "resize_regions", "why")

    def test_refusal_in_parallel_apply_worker_reaches_the_caller(self):
        # In a subprocess with a hard timeout: the failure mode being guarded
        # includes a hang, which must not wedge the suite.
        code = (
            "import numpy as np, pandas as pd\n"
            "from fragmentomics_tools.annotation import AnnotationCannotFollowError\n"
            "from fragmentomics_tools.dataframe import RegionDataFrame\n"
            "from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray\n"
            "from fragmentomics_tools.region import Region\n"
            "def widen(row):\n"
            "    f = RegionDataFrame(pd.DataFrame({'contig': ['chr1'],\n"
            "        'start': [1000], 'stop': [1100], 'strand': ['+']}), ref='hg38')\n"
            "    f['ann'] = [RegionFragmentArray(np.array([0]), np.array([30]),\n"
            "        Region('chr1', 1000, 1100, '+', ref='hg38'), max_frag_len=100)]\n"
            "    f.expand_regions(0, 1)\n"
            "rdf = RegionDataFrame(pd.DataFrame({'contig': ['chr1'] * 4,\n"
            "    'start': [0, 10, 20, 30], 'stop': [5, 15, 25, 35]}), ref='hg38')\n"
            "try:\n"
            "    rdf.parallel_apply(widen, n_workers=2, verbose=False)\n"
            "except AnnotationCannotFollowError as e:\n"
            "    print('TYPED', e.column, e.method)\n"
            "except BaseException as e:\n"
            "    print('OTHER', type(e).__name__)\n"
            "else:\n"
            "    print('RETURNED')\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=REPO,
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "TYPED ann expand_regions"
