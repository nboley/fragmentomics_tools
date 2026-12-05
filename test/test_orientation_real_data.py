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

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "test" / "fixtures" / "orientation_manifest.tsv"
SRDF_MANIFEST = REPO / "test" / "fixtures" / "srdf_differential_manifest.tsv"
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


def _rfa_field_names():
    """Every `RegionFragmentArray.__init__` field, read from the signature.

    Derived rather than listed so a field added to the constructor is
    compared automatically. A hand-kept list once omitted gc and all four
    methylation arrays and mutants corrupting them passed the differential.
    The one derivation lives in the capture script, which the frozen SRDF
    reference digests with.
    """
    return _load_capture_module().rfa_field_names()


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


# ── Frozen SRDF differential reference (Phase 4a-i, F3) ──────────────────
#
# srdf_differential_manifest.tsv was captured from the SRDF override path
# while it still ran. 4a-ii deleted the overrides, so the manifest is the
# only record of their behaviour; the single layer-2 path is checked against
# it here, through both the SRDF methods and the geometry free functions.

SRDF_VALID_STATUS = {"correct", "refused"}
# `status` is part of the comparison: a row flipping between data and a
# refusal is a contract change, not noise.
SRDF_COMPARE_KEYS = ["op", "dataset", "n", "sha256_16", "status"]
# Datasets the override refuses on every transform. `oriented` is the P1
# contract (owner ruling). The `hg19` dataset (the hg38 h5 attached under
# ref="hg19") was retired 2026-12-04, owner decision: attaching now checks
# the h5 against the frame's ref and refuses it, and its 8 refused rows were
# removed from the manifest. Synthetic hg19 coverage lives in
# test_region_dataframe_ops.py.
SRDF_REFUSED_DATASETS = {"oriented"}


def _srdf_manifest():
    df = pd.read_csv(SRDF_MANIFEST, sep="\t")
    df["ds"] = df["dataset"].str.split("/").str[0]
    return df


class TestSrdfManifestIntegrity:
    """Structural guards on the frozen reference -- no real data needed.
    They block the tracking being dropped silently by a regeneration."""

    def test_parsable_with_status_column(self):
        df = pd.read_csv(SRDF_MANIFEST, sep="\t")
        assert list(df.columns) == ["op", "dataset", "n", "sha256_16", "status", "note"]
        assert "status" in SRDF_COMPARE_KEYS

    def test_status_values_are_from_allowed_set(self):
        bad = set(_srdf_manifest()["status"]) - SRDF_VALID_STATUS
        assert not bad, f"Unknown status values: {bad}"

    def test_every_differential_transform_and_dataset_is_frozen(self):
        cap = _load_capture_module()
        df = _srdf_manifest()
        have = set(zip(df["op"], df["ds"]))
        want = {(f"srdf_{label}", ds)
                for label, _, _ in cap.SRDF_OPS for ds in cap.SRDF_DATASETS}
        assert want <= have, f"missing from the frozen reference: {sorted(want - have)}"
        extra = {k for k in have if k[0].startswith("srdf_")} - want
        assert not extra, f"frozen ops the differential no longer runs: {sorted(extra)}"

    def test_dataset_tuple_and_row_count_are_pinned(self):
        """F9: pinned independently of SRDF_DATASETS, which the integrity
        test above derives its expectation from. Dropping a dataset together
        with its manifest rows must fail here."""
        cap = _load_capture_module()
        assert tuple(cap.SRDF_DATASETS) == ("plain", "weighted", "reindexed", "oriented")
        df = _srdf_manifest()
        assert len(df) == 911
        srdf = df[df["op"].str.startswith("srdf_")]
        assert srdf.groupby("ds").size().to_dict() == {
            "plain": 300, "weighted": 300, "reindexed": 300, "oriented": 8}

    def test_refusals_are_recorded_as_refusals(self):
        df = _srdf_manifest()
        srdf = df[df["op"].str.startswith("srdf_")]
        refused = srdf[srdf["status"] == "refused"]
        assert set(refused["ds"]) == SRDF_REFUSED_DATASETS
        # One refusal row per (op, dataset), never fragment rows.
        assert (refused["n"] == 0).all()
        assert (refused["dataset"].str.endswith("/refused")).all()
        assert not (srdf["ds"].isin(SRDF_REFUSED_DATASETS)
                    & (srdf["status"] != "refused")).any()
        assert refused.groupby(["op", "ds"]).size().eq(1).all()

    def test_no_pinned_broken_rows_remain(self):
        """Same rule as the orientation manifest: a known-wrong row may not
        be frozen as reference data."""
        df = _srdf_manifest()
        assert not df["status"].str.startswith("pinned_broken").any()

    def test_field_list_matches_constructor(self):
        """A field added to RegionFragmentArray.__init__ is not in any frozen
        digest. This fails until the reference is re-captured, deliberately."""
        df = _srdf_manifest()
        row = df[df["op"] == "fields"]
        assert len(row) == 1
        assert row["note"].iloc[0].split(",") == _rfa_field_names()

    def test_reference_is_not_vacuous(self):
        df = _srdf_manifest()
        data = df[df["op"].str.startswith("srdf_") & (df["status"] == "correct")]
        per_op = data.groupby("op")["n"].sum()
        assert len(per_op) == len(_load_capture_module().SRDF_OPS)
        assert (per_op > 0).all(), per_op


@pytest.mark.requires_real_data
class TestSrdfFrozenReference:
    """The single layer-2 path against the frozen reference. NEVER regenerate
    the manifest to make a diff go away: a bioframe change once moved merge
    output by 592 real intervals and was written up as a deliberate fixture
    movement."""

    @staticmethod
    def _diff(got, want):
        g = got[SRDF_COMPARE_KEYS].sort_values(SRDF_COMPARE_KEYS).reset_index(drop=True)
        w = want[SRDF_COMPARE_KEYS].sort_values(SRDF_COMPARE_KEYS).reset_index(drop=True)
        if g.equals(w):
            return None
        m = w.merge(g, on=["op", "dataset"], how="outer",
                    suffixes=("_frozen", "_now"), indicator=True)
        moved = m[(m["_merge"] != "both")
                  | (m["sha256_16_frozen"] != m["sha256_16_now"])
                  | (m["n_frozen"] != m["n_now"])
                  | (m["status_frozen"] != m["status_now"])]
        return moved.to_string(index=False, max_rows=60)

    def _fail(self, path, diff):
        pytest.fail(
            f"The {path} path no longer matches the frozen SRDF reference "
            f"({SRDF_MANIFEST.name}).\n"
            "Do NOT regenerate to make this pass. Find out why it moved; "
            "re-capture only for a movement you can explain and record.\n\n"
            + diff
        )

    @pytest.mark.parametrize("path", ["method", "free"])
    def test_single_path_matches_frozen_reference(self, request, path):
        """Every row, refusals included, byte-for-byte. The SRDF methods and
        the geometry free functions are the same layer-2 path since 4a-ii;
        both are run so neither can bypass it unnoticed."""
        _require_real_data(request)
        cap = _load_capture_module()
        got = cap.capture_srdf_differential(path)
        want = _srdf_manifest()
        want = want[want["op"] != "input"]
        diff = self._diff(got, want)
        if diff is not None:
            self._fail(path, diff)

    def test_inputs_match_frozen_reference(self, request):
        """The h5 and BED the reference was captured from. Kept apart from
        the digest comparison so a changed input reads as one, not as a
        transform that moved."""
        _require_real_data(request)
        want = _srdf_manifest()
        want = want[want["op"] == "input"]
        assert sorted(want["dataset"]) == ["ctcf_source", "h5"]
        got = pd.DataFrame(_load_capture_module().input_provenance())
        keys = ["dataset", "n", "sha256_16", "note"]
        g = got[keys].sort_values("dataset").reset_index(drop=True)
        w = want[keys].sort_values("dataset").reset_index(drop=True)
        assert g.astype(str).equals(w.astype(str)), (
            "An input of the frozen SRDF reference changed; the reference no "
            "longer describes these files.\n"
            + w.merge(g, on="dataset", suffixes=("_frozen", "_now")).to_string())
