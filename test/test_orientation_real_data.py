"""Assert the committed orientation manifest still describes reality.

Fragment orientation — how ``from_fragments_h5`` flips coordinates and swaps
strands for minus-strand regions — is the silent-failure mode the layering
refactor is most likely to break.  Phases 3-4 move the four SRDF geometry
overrides that keep fragment arrays coupled to region coordinates, and getting
the flip wrong silently destroys strand asymmetry rather than raising.

This test regenerates the orientation manifest from real data (one deep h5,
20 CTCF regions, three strand queries per region, SRDF resize and binning
coupling) and compares it to the committed copy.  A movement fails the suite
on the commit that causes it.

It reuses ``scripts/capture_orientation_fixtures.py`` rather than
reimplementing the digest logic, for the same reason the interval test does:
a second implementation of the digest can drift from the one that produced
the committed file.

Marked ``requires_real_data``: the inputs live on EFS.  Skips when absent
under ``make test``; ``make test-realdata`` refuses to skip.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "test" / "fixtures" / "orientation_manifest.tsv"
CAPTURE = REPO / "scripts" / "capture_orientation_fixtures.py"

EFS_INPUTS = [
    Path("/efs/analytics/nathanboley/biomarker-projects/data_cache/DC4-16709"
         "/764d5ce67737e478b927fc0ef17f2df1-86-AC-124104-Lib1_DC4-16709_S22.hg38.fragments.h5"),
    Path("/efs/analytics/lily/ssDNA/top_1000_TF/CTCF.hg38.bed"),
]


def _load_capture_module():
    """Import the capture script by path — ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location("_capture_orientation", CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _missing_inputs():
    return [str(p) for p in EFS_INPUTS if not p.exists()]


def _require_real_data(request):
    missing = _missing_inputs()
    if not missing:
        return
    if request.config.getoption("--realdata", default=False):
        pytest.fail(
            "--realdata was requested but these inputs are missing:\n  "
            + "\n  ".join(missing)
            + "\nThis target exists so a real-data check cannot silently skip."
        )
    pytest.skip(f"real-data inputs unavailable: {missing[0]} (and possibly others)")


VALID_STATUS_VALUES = {"correct"}


class TestManifestFileIntegrity:
    """Structural checks on the committed manifest — no real data needed."""

    def test_manifest_file_is_committed_and_parsable(self):
        assert MANIFEST.exists(), f"{MANIFEST} is missing"
        df = pd.read_csv(MANIFEST, sep="\t")
        assert list(df.columns) == [
            "op", "dataset", "n", "sha256_16", "status", "note",
        ]
        assert len(df) > 0

    def test_status_values_are_from_allowed_set(self):
        df = pd.read_csv(MANIFEST, sep="\t")
        bad = set(df["status"].unique()) - VALID_STATUS_VALUES
        assert not bad, f"Unknown status values in manifest: {bad}"

    def test_no_pinned_broken_rows_remain(self):
        """All construction-time defects are fixed — no pinned_broken rows
        should remain in the manifest."""
        df = pd.read_csv(MANIFEST, sep="\t")
        broken = df[df["status"].str.startswith("pinned_broken")]
        assert len(broken) == 0, (
            f"{len(broken)} pinned_broken rows remain in manifest after "
            "autoflip removal — regenerate the manifest."
        )


@pytest.mark.requires_real_data
class TestOrientationManifestStillDescribesReality:
    def test_regenerated_manifest_matches_the_committed_one(self, request):
        """The actual regression net.

        Compares op/dataset/n/sha256_16/status. The ``note`` column is
        excluded: it carries human-readable context that legitimately changes.
        """
        _require_real_data(request)

        cap = _load_capture_module()
        regenerated = pd.concat(
            [pd.DataFrame(cap.input_provenance()), cap.capture()],
            ignore_index=True,
        )

        committed = pd.read_csv(MANIFEST, sep="\t")
        keys = ["op", "dataset", "n", "sha256_16", "status"]

        got = regenerated[keys].sort_values(keys).reset_index(drop=True)
        want = committed[keys].sort_values(keys).reset_index(drop=True)

        if not got.equals(want):
            merged = want.merge(
                got, on=["op", "dataset"], how="outer", suffixes=("_committed", "_now")
            )
            moved = merged[
                (merged["sha256_16_committed"] != merged["sha256_16_now"])
                | (merged["n_committed"] != merged["n_now"])
            ]
            pytest.fail(
                "The committed orientation manifest no longer describes real-data output.\n"
                "If this change is intended, regenerate with\n"
                "  PYTHONPATH=<worktree> python scripts/capture_orientation_fixtures.py "
                "--out test/fixtures/orientation_manifest.tsv\n"
                "and record WHY the movement is correct.\n"
                "A movement recorded without investigation is how a "
                "592-interval regression got rationalised once already.\n\n"
                + moved.to_string(index=False)
            )


@pytest.mark.requires_real_data
class TestStrandSymmetryInvariant:
    """Verify the no-autoflip invariant holds on real data.

    After removing construction-time autoflip, loading with strand="-"
    must produce the same array data as loading strandless — both return
    unflipped genomic-order data.  Orientation is deferred to the consumer
    layer via reverse_strand() or make_data_direction_match_strand().
    """

    def test_symmetry_rows_all_pass(self, request):
        _require_real_data(request)

        cap = _load_capture_module()
        manifest = pd.concat(
            [pd.DataFrame(cap.input_provenance()), cap.capture()],
            ignore_index=True,
        )

        sym_rows = manifest[manifest["op"] == "symmetry_reverse_strandless_vs_minus"]
        assert len(sym_rows) > 0, "No symmetry rows found"

        failures = sym_rows[sym_rows["n"] == 0]
        if len(failures) > 0:
            pytest.fail(
                f"Strand symmetry broken for {len(failures)} regions:\n"
                + failures[["dataset", "note"]].to_string(index=False)
            )


@pytest.mark.requires_real_data
class TestWeightsSymmetryInvariant:
    """Verify the weights no-autoflip invariant on real data.

    After removing construction-time autoflip, weights from a minus-strand
    load must be identical to weights from a strandless load — both in
    original genomic order.
    """

    def test_weights_symmetry_rows_all_pass(self, request):
        _require_real_data(request)

        cap = _load_capture_module()
        manifest = pd.concat(
            [pd.DataFrame(cap.input_provenance()), cap.capture()],
            ignore_index=True,
        )

        sym_rows = manifest[
            manifest["op"] == "symmetry_weights_strandless_vs_minus"
        ]
        assert len(sym_rows) > 0, "No weights symmetry rows found"

        failures = sym_rows[sym_rows["n"] == 0]
        if len(failures) > 0:
            pytest.fail(
                f"Weights symmetry broken for {len(failures)} regions:\n"
                + failures[["dataset", "note"]].to_string(index=False)
            )


def _position_weights(starts, stops, supp_data):
    """Position-dependent weights, so a misordered weights array is visible."""
    if len(starts) == 0:
        return np.array([], dtype=np.float64)
    mids = (starts.astype(np.float64) + stops.astype(np.float64)) / 2.0
    return 1.0 + mids / 1e9


def _rfa_field_names():
    """Every `RegionFragmentArray.__init__` field, read from the signature.

    Derived rather than listed so a field added to the constructor is
    compared automatically. A hand-kept list once omitted gc and all four
    methylation arrays -- the same field-by-field drift behind the autoflip
    defects -- and mutants corrupting them passed the differential.
    """
    import inspect
    from fragmentomics_tools.fragment_array import RegionFragmentArray
    params = inspect.signature(RegionFragmentArray.__init__).parameters
    # `validate_data` is a constructor switch, not stored state.
    return [p for p in params if p not in ("self", "validate_data")]


def _rfa_fields(rfa):
    out = {}
    for name in _rfa_field_names():
        v = getattr(rfa, name)
        if name == "region":
            v = (v.chrom, v.start, v.stop, v.strand, v.ref)
        elif v is not None and not np.isscalar(v) and not isinstance(v, bool):
            v = np.asarray(v)
        out[name] = v
    # Which optional fields were default-allocated decides what later
    # subsets pass through as None, so it is state worth comparing too.
    out["_default_fields"] = frozenset(rfa._default_fields)
    out["dense"] = rfa.dense_array
    return out


def _assert_rfa_equal(got, want, where):
    g, w = _rfa_fields(got), _rfa_fields(want)
    assert g.keys() == w.keys()
    for key in w:
        if isinstance(w[key], np.ndarray):
            assert isinstance(g[key], np.ndarray), f"{where}: {key} is {g[key]!r}"
            assert g[key].dtype == w[key].dtype, f"{where}: {key} dtype"
            assert np.array_equal(g[key], w[key]), f"{where}: {key} differs"
        else:
            assert g[key] == w[key], f"{where}: {key} {g[key]!r} != {w[key]!r}"


@pytest.mark.requires_real_data
class TestOnResizeMatchesSrdfOverrides:
    """Differential: the `PositionalAnnotation` hook path against the four
    SRDF geometry overrides, on real data.

    Phase 4a-i only. While the overrides still run they are the reference
    implementation; 4a-ii deletes them, after which this comparison cannot be
    written. The hook path is what 4a-ii must reproduce: the layer-2 free
    function moves the coordinates (and, for binning, duplicates each parent
    row's annotation onto its windows), then `on_resize` runs per row with
    that row's new region from `iter_regions` -- strand and ref included,
    unlike the overrides' `iter_region_row`.
    """

    @pytest.fixture(scope="class")
    def srdfs(self, request):
        _require_real_data(request)
        from fragments_h5 import FragmentsH5
        from fragmentomics_tools.dataframe import SampleAndRegionDataFrame

        cap = _load_capture_module()
        regions = cap.select_regions(cap.CTCF_SRC)[:10]
        h5 = FragmentsH5(str(cap.H5_PATH), cache_pointers=False)
        frame = pd.DataFrame({
            "contig": [r[0] for r in regions],
            "start": [r[1] for r in regions],
            "stop": [r[2] for r in regions],
            # +, -, . cycle so every strand path is exercised.
            "strand": [("+", "-", ".")[i % 3] for i in range(len(regions))],
            "sample_id": ["test_sample"] * len(regions),
            "frag_h5": [h5] * len(regions),
        })
        plain = SampleAndRegionDataFrame(frame.copy(), ref="hg38")
        plain = plain.attach_fragment_arrays(n_workers=1, verbose=0)
        weighted = SampleAndRegionDataFrame(frame.copy(), ref="hg38")
        weighted = weighted.attach_fragment_arrays(
            n_workers=1, verbose=0, generate_weights_callback=_position_weights,
        )
        reindexed = weighted.copy()
        reindexed.index = pd.RangeIndex(100, 100 + len(reindexed))
        # Consumer-oriented: stranded rows put through
        # make_data_direction_match_strand, so every "-" row is is_flipped=True.
        # Strandless rows are left alone; that call raises TypeError on them.
        oriented = weighted.copy()
        oriented["fragment_array"] = [
            fa.make_data_direction_match_strand() if fa.strand in ("+", "-") else fa
            for fa in weighted["fragment_array"]
        ]
        # Non-hg38: built and attached under ref="hg19", so the arrays carry
        # hg19 regions. The coordinates are the same hg38 sites; only the
        # reference label differs, which is the dimension under test.
        hg19 = SampleAndRegionDataFrame(frame.copy(), ref="hg19")
        hg19 = hg19.attach_fragment_arrays(
            n_workers=1, verbose=0, generate_weights_callback=_position_weights,
        )
        yield {"plain": plain, "weighted": weighted, "reindexed": reindexed,
               "oriented": oriented, "hg19": hg19}
        h5.close()

    # (label, override call, free-function call). Every transform shrinks;
    # widening is refused by the overrides and is 4a-ii's refusal problem.
    OPS = [
        ("resize_1024",
         lambda s: s.resize_regions(1024),
         lambda g, s: g.resize_regions(s, 1024)),
        # An ndarray: a plain list fails in Region.get_resize_starts.
        ("resize_per_row",
         lambda s: s.resize_regions(np.arange(600, 600 + 37 * len(s), 37)),
         lambda g, s: g.resize_regions(s, np.arange(600, 600 + 37 * len(s), 37))),
        ("bin_512_valid",
         lambda s: s.bin_regions_into_windows(512, mode="valid"),
         lambda g, s: g.bin_regions_into_windows(s, 512, "valid")),
        ("bin_512_stride_128_valid",
         lambda s: s.bin_regions_into_windows(512, mode="valid", stride=128),
         lambda g, s: g.bin_regions_into_windows(s, 512, "valid", 128)),
        ("bin_256_exact",
         lambda s: s.bin_regions_into_windows(256, mode="exact"),
         lambda g, s: g.bin_regions_into_windows(s, 256, "exact")),
        ("truncate_100_37",
         lambda s: s.truncate_regions(100, 37),
         lambda g, s: g.truncate_regions(s, 100, 37)),
        ("truncate_strand_aware",
         lambda s: s.truncate_regions(300, 11, strand_aware=True),
         lambda g, s: g.truncate_regions(s, 300, 11, strand_aware=True)),
        ("resize_boundaries_shrink",
         lambda s: s._resize_region_boundaries(left=50, right=-80),
         lambda g, s: g._resize_region_boundaries(s, left=50, right=-80)),
    ]

    @pytest.mark.parametrize("dataset", ["plain", "weighted", "reindexed"])
    @pytest.mark.parametrize("label,override,free", OPS, ids=[o[0] for o in OPS])
    def test_hook_path_equals_override_path(self, srdfs, dataset, label, override, free):
        from fragmentomics_tools import geometry
        from fragmentomics_tools.annotation import PositionalAnnotation

        srdf = srdfs[dataset]
        want = override(srdf.copy())

        moved = free(geometry, srdf.copy())
        # Precondition: the free function must NOT have touched the arrays,
        # or this test would compare the override against itself.
        stale = [
            (r.start, r.stop) != (fa.region.start, fa.region.stop)
            for r, fa in zip(moved.itertuples(), moved["fragment_array"])
        ]
        assert any(stale), f"{label}: free function already resized the arrays"

        assert all(isinstance(v, PositionalAnnotation) for v in moved["fragment_array"])
        got_arrays = [
            fa.on_resize(region)
            for region, fa in zip(moved.iter_regions(), moved["fragment_array"])
        ]

        assert list(moved.index) == list(want.index), f"{label}: index"
        coord_cols = ["contig", "start", "stop", "strand", "sample_id"]
        pd.testing.assert_frame_equal(
            pd.DataFrame(moved[coord_cols]), pd.DataFrame(want[coord_cols]),
        )
        assert len(got_arrays) == len(want) > 0
        n_frags = 0
        for i, (got_fa, want_fa) in enumerate(zip(got_arrays, want["fragment_array"])):
            _assert_rfa_equal(got_fa, want_fa, f"{dataset}/{label} row {i}")
            n_frags += len(want_fa.starts_0)
        # Guard against a vacuous pass on empty arrays.
        assert n_frags > 0, f"{label}: no fragments survived; comparison is vacuous"

    @staticmethod
    def _hook(geometry, free, srdf):
        moved = free(geometry, srdf)
        return moved, [
            fa.on_resize(region)
            for region, fa in zip(moved.iter_regions(), moved["fragment_array"])
        ]

    @pytest.mark.parametrize("label,override,free", OPS, ids=[o[0] for o in OPS])
    def test_oriented_input_is_refused_by_both_paths(self, srdfs, label, override, free):
        """Pinned current contract: a frame holding is_flipped=True arrays is
        refused by BOTH paths, through `subset_by_region`'s P1 guard. Before
        that guard, both returned arrays trimmed from the wrong ends."""
        from fragmentomics_tools import geometry

        srdf = srdfs["oriented"]
        assert any(fa.is_flipped for fa in srdf["fragment_array"])
        with pytest.raises(ValueError, match="is_flipped=True"):
            override(srdf.copy())
        with pytest.raises(ValueError, match="is_flipped=True"):
            self._hook(geometry, free, srdf.copy())

    @pytest.mark.parametrize("label,override,free", OPS, ids=[o[0] for o in OPS])
    def test_non_hg38_paths_diverge(self, srdfs, label, override, free):
        """Pinned CURRENT behaviour, which the two paths do not share.

        The override reads rows through `iter_region_row`, which drops the
        frame's ref and falls back to the default (hg38), so the intersection
        with an hg19 array raises. The hook reads `iter_regions`, keeps hg19,
        and succeeds. 4a-ii deletes the override, so it turns this refusal
        into success whether or not anyone decides that deliberately. When
        that happens, the override half of this test must be rewritten as a
        recorded decision, not deleted silently.
        """
        from fragmentomics_tools import geometry

        srdf = srdfs["hg19"]
        assert srdf.ref == "hg19"
        assert all(fa.region.ref == "hg19" for fa in srdf["fragment_array"])
        with pytest.raises(ValueError, match="different references"):
            override(srdf.copy())

        moved, got = self._hook(geometry, free, srdf.copy())
        # The hook's hg19 answer is the hg38 reference answer relabelled:
        # every field equal except region.ref.
        want = override(srdfs["weighted"].copy())
        assert len(got) == len(want) > 0
        n_frags = 0
        for i, (g, w) in enumerate(zip(got, want["fragment_array"])):
            assert g.region.ref == "hg19"
            gf, wf = _rfa_fields(g), _rfa_fields(w)
            assert gf["region"][:4] == wf["region"][:4], f"{label} row {i}: region"
            gf["region"] = wf["region"] = None
            for key in wf:
                if isinstance(wf[key], np.ndarray):
                    assert np.array_equal(gf[key], wf[key]), f"{label} row {i}: {key}"
                else:
                    assert gf[key] == wf[key], f"{label} row {i}: {key}"
            n_frags += len(w.starts_0)
        assert n_frags > 0

    @staticmethod
    def _assert_frames_equal(got, want, where):
        assert list(got.index) == list(want.index), f"{where}: index"
        coord_cols = ["contig", "start", "stop", "strand", "sample_id"]
        pd.testing.assert_frame_equal(
            pd.DataFrame(got[coord_cols]), pd.DataFrame(want[coord_cols]),
        )
        assert len(want) > 0
        n_frags = 0
        for i, (g, w) in enumerate(zip(got["fragment_array"], want["fragment_array"])):
            _assert_rfa_equal(g, w, f"{where} row {i}")
            n_frags += len(w.starts_0)
        assert n_frags > 0, f"{where}: comparison is vacuous"

    # Overrides that accept `inplace`; bin_regions_into_windows does not.
    INPLACE_OPS = [
        ("resize_1024",
         lambda s, ip: s.resize_regions(1024, inplace=ip),
         lambda g, s: g.resize_regions(s, 1024, inplace=True)),
        ("truncate_100_37",
         lambda s, ip: s.truncate_regions(100, 37, inplace=ip),
         lambda g, s: g.truncate_regions(s, 100, 37, inplace=True)),
        ("resize_boundaries_shrink",
         lambda s, ip: s._resize_region_boundaries(left=50, right=-80, inplace=ip),
         lambda g, s: g._resize_region_boundaries(s, left=50, right=-80, inplace=True)),
    ]

    @pytest.mark.parametrize("dataset", ["weighted", "reindexed"])
    @pytest.mark.parametrize("label,override,free", INPLACE_OPS,
                             ids=[o[0] for o in INPLACE_OPS])
    def test_inplace_keeps_callers_frame_in_sync(
        self, srdfs, dataset, label, override, free,
    ):
        """`inplace=True` must leave the CALLER's frame, arrays included,
        equal to the non-inplace result. The overrides achieve this because
        `super()` returns the caller's own object and the override then
        assigns `fragment_array` on it; 4a-ii's hook path must do the same,
        which the second half simulates."""
        from fragmentomics_tools import geometry

        srdf = srdfs[dataset]
        want = override(srdf.copy(), False)

        caller = srdf.copy()
        override(caller, True)
        self._assert_frames_equal(caller, want, f"{dataset}/{label} override inplace")

        caller = srdf.copy()
        free(geometry, caller)
        caller["fragment_array"] = [
            fa.on_resize(region)
            for region, fa in zip(caller.iter_regions(), caller["fragment_array"])
        ]
        self._assert_frames_equal(caller, want, f"{dataset}/{label} hook inplace")

    def test_discard_invalid_resizes_near_contig_end(self, srdfs):
        """Rows dropped mid-operation are where array/frame row alignment can
        slip. `discard_buffer_bp` is set so the row(s) whose shrunk window
        sits closest to its contig end are discarded, and the survivors are
        compared between the override and the hook path."""
        from fragmentomics_tools import geometry
        from fragmentomics_tools.contig import CONTIG_LENGTHS

        srdf = srdfs["reindexed"]
        size = 512
        probe = geometry.resize_regions(srdf.copy(), size)
        room = np.array([
            min(r.start, CONTIG_LENGTHS[srdf.ref][r.contig] - r.stop)
            for r in probe.itertuples()
        ])
        # Drop the row(s) nearest a contig edge, keep the rest.
        buffer = int(room.min()) + 1
        assert (room < buffer).sum() >= 1 and (room >= buffer).sum() >= 2

        want = srdf.copy().resize_regions(
            size, discard_invalid_resizes=True, discard_buffer_bp=buffer,
        )
        moved = geometry.resize_regions(
            srdf.copy(), size, discard_invalid_resizes=True, discard_buffer_bp=buffer,
        )
        assert len(want) == (room >= buffer).sum() < len(srdf)
        # The dropped row must not be the last, or a misalignment would
        # only show as a length mismatch.
        dropped = [i for i, r in enumerate(room) if r < buffer]
        assert min(dropped) < len(srdf) - 1, "pick a buffer dropping a non-final row"
        moved["fragment_array"] = [
            fa.on_resize(region)
            for region, fa in zip(moved.iter_regions(), moved["fragment_array"])
        ]
        self._assert_frames_equal(moved, want, "discard_invalid_resizes")


@pytest.mark.requires_real_data
class TestOverrideRefusals:
    """The three refusals the SRDF overrides make today when fragment arrays
    are attached. Design rule 2: 4a-ii must match them, and 4a-ii deletes the
    code that makes them, so they are pinned here against the code that runs.
    Each pins the exception type, a message substring, and that the caller's
    frame is untouched."""

    @pytest.fixture(scope="class")
    def srdf(self, request):
        _require_real_data(request)
        from fragments_h5 import FragmentsH5
        from fragmentomics_tools.dataframe import SampleAndRegionDataFrame

        cap = _load_capture_module()
        regions = cap.select_regions(cap.CTCF_SRC)[:3]
        h5 = FragmentsH5(str(cap.H5_PATH), cache_pointers=False)
        frame = pd.DataFrame({
            "contig": [r[0] for r in regions],
            "start": [r[1] for r in regions],
            "stop": [r[2] for r in regions],
            "strand": ["+", "-", "."],
            "sample_id": ["test_sample"] * len(regions),
            "frag_h5": [h5] * len(regions),
        })
        srdf = SampleAndRegionDataFrame(frame, ref="hg38")
        yield srdf.attach_fragment_arrays(n_workers=1, verbose=0)
        h5.close()

    REFUSALS = [
        ("expand_regions", lambda s: s.expand_regions(10, 10),
         "can not expand regions"),
        ("expand_regions_zero", lambda s: s.expand_regions(0, 0),
         "can not expand regions"),
        ("bin_full", lambda s: s.bin_regions_into_windows(256, mode="full"),
         "must be 'exact' or 'valid'"),
        ("resize_widen", lambda s: s.resize_regions(int(s.region_lengths.max()) + 1),
         "can not expand regions"),
    ]

    @pytest.mark.parametrize("label,op,msg", REFUSALS, ids=[r[0] for r in REFUSALS])
    def test_refused_and_frame_untouched(self, srdf, label, op, msg):
        caller = srdf.copy()
        coords_before = caller[["contig", "start", "stop", "strand"]].copy()
        arrays_before = list(caller["fragment_array"])
        with pytest.raises(ValueError, match=msg):
            op(caller)
        pd.testing.assert_frame_equal(
            caller[["contig", "start", "stop", "strand"]], coords_before,
        )
        assert all(a is b for a, b in zip(caller["fragment_array"], arrays_before))


@pytest.mark.requires_real_data
class TestOrientationCrossProcessDeterminism:
    """Orientation digests must be stable across processes.

    Same pattern as the interval cross-process test: two subprocesses,
    no PYTHONHASHSEED pinning, compare outputs.
    """

    def test_two_subprocesses_agree(self, request):
        _require_real_data(request)

        import subprocess
        import sys

        script = (
            "import sys; sys.path.insert(0, %r)\n"
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('c', %r)\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "print(m.capture()[['op','dataset','n','sha256_16']].to_csv(index=False))\n"
        ) % (str(REPO), str(CAPTURE))

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO)
        env.pop("PYTHONHASHSEED", None)

        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=env,
                timeout=900,
            )
            assert r.returncode == 0, f"subprocess failed:\n{r.stderr[-2000:]}"
            outs.append(r.stdout)

        assert outs[0] == outs[1], (
            "Orientation digests differ between two processes on identical input. "
            "Something iterates a set or dict ordered by hash randomisation. "
            "Check that fragment arrays are sorted deterministically."
        )
