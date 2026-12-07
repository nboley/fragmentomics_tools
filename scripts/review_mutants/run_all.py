#!/usr/bin/env python3
"""One runner for all fragmentomics_tools 2.0.0 review mutant harnesses.

Applies each harness's mutants, one at a time, to a scratch copy of a given
tree (a `git archive` export, NOT a worktree -- this script never touches
the input tree and never runs `git` against it), runs that harness's own
test selection with the pinned interpreter under a timeout, restores the
mutated file from the pristine copy, and writes one TSV row per mutant.

The mutant (old, new) text for every id below is copied VERBATIM from the
harness that defined it (see README.md's inventory table for provenance).
This script does not change what any mutant does. The only thing changed
from the originals is path handling: every original harness either
hard-codes a worktree path that no longer exists
(`.claude/worktrees/v2-4a-ii`), reads it from `$MUT_TREE`, or assumes it is
run with cwd inside the live editable-install checkout. None of those hold
for a disposable scratch copy, so this script takes the tree as a CLI
argument and sets both cwd and PYTHONPATH to the scratch copy for every
harness (verified once per run via `fragmentomics_tools.__file__`).

Usage:
    run_all.py TREE --tsv OUT.tsv [--workers N] [--scratch-root DIR]
               [--harness NAME ...] [--mutant ID ...] [--keep-scratch]

TREE must be a plain directory (a `git archive` export or similar), not a
git working tree / worktree.
"""
import argparse
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

PY = "/home/nathanboley/miniconda3/envs/biomarker_env/bin/python"
PY_BIN_DIR = str(Path(PY).parent)

DF = "fragmentomics_tools/dataframe.py"
FA = "fragmentomics_tools/fragment_array/fragment_array.py"
RG = "fragmentomics_tools/region.py"
GE = "fragmentomics_tools/geometry.py"
AN = "fragmentomics_tools/annotation.py"
PP = "background_model/band_model/preprocess.py"
CAP = "scripts/capture_orientation_fixtures.py"

# ===========================================================================
# Harness 1: 4a_ii/mutants.py (implementer's own mutants for phase 4a-ii)
# ===========================================================================
_4A_II_MUTANTS = {
 "M1_containment_per_row_after_transform": (GE,
  '''    if not contained.all():
        for col, can_widen in columns:''',
  '''    for col, _ in columns:
        vals = list(out[col])
        for i, (v, r) in enumerate(zip(vals, out.iter_regions())):
            if isinstance(v, PositionalAnnotation) and not contained[i] and not v.can_widen:
                raise AnnotationCannotFollowError(col, method, f"output row {i}")
            vals[i] = v.on_resize(r) if isinstance(v, PositionalAnnotation) else v
        out[col] = vals
    return out
    if not contained.all():
        for col, can_widen in columns:'''),
 "M2_discovery_by_has_fragment_array": (GE,
  '''    found = []
    for col in rdf.columns:''',
  '''    return [("fragment_array", False)] if "fragment_array" in rdf.columns else []
    found = []
    for col in rdf.columns:'''),
 "M3_hook_region_without_strand": (GE,
  '''    regions = list(out.iter_regions())''',
  '''    from fragmentomics_tools.region import Region
    regions = [Region(r.contig, r.start, r.stop, ref=out.ref) for r in out.itertuples()]'''),
 "M5a_center_on_summit_bypasses_layer2": (GE,
  '''@_follows_annotations
def center_on_summit(''', '''def center_on_summit('''),
 "M5b_motif_bypasses_layer2": (DF,
  '''        self = _apply_geometry(self, recentre, "center_regions_on_tf_motif")''',
  '''        self = recentre(self)'''),
 "M5c_truncate_bypasses_layer2": (GE,
  '''@_follows_annotations
def truncate_regions(''', '''def truncate_regions('''),
 "M4_lift_over_keyed_on_has_fragment_array": (DF,
  '''        columns = _positional_columns(self)
        if columns:''',
  '''        columns = [("fragment_array", False)] if "fragment_array" in self.columns else []
        if columns:'''),
}

# ===========================================================================
# Harness 2 & 3 shared mutants: the R1-R15 reviewer mutants, defined once in
# 4a_ii_review/mutants_review.py and reused unchanged by 4a_ii_fix/mutants_fix.py
# ===========================================================================
_R_MUTANTS = {
 "R1_parent_by_new_index_label": (GE,
  "    parent = out[_PARENT_POS].to_numpy()\n",
  "    parent = rdf.index.get_indexer(out.index)\n"),
 "R1b_parent_by_output_position": (GE,
  "    parent = out[_PARENT_POS].to_numpy()\n",
  "    parent = np.minimum(np.arange(len(out)), len(rdf) - 1)\n"),
 "R2_refuse_after_hooks": (GE,
  "    contained = (new_start >= old_start[parent]) & (new_stop <= old_stop[parent])\n"
  "    if not contained.all():\n",
  "    contained = (new_start >= old_start[parent]) & (new_stop <= old_stop[parent])\n"
  "    for col, _ in columns:\n"
  "        out[col] = [v.on_resize(r) if isinstance(v, PositionalAnnotation) and c else v\n"
  "                    for v, r, c in zip(out[col], out.iter_regions(), contained)]\n"
  "    if not contained.all():\n"),
 "R3_can_widen_ignored": (GE,
  "            if can_widen:\n                continue\n",
  "            pass\n"),
 "R3b_can_widen_any_not_all": (GE,
  "found.append((col, all(bool(v.can_widen) for v in hits)))",
  "found.append((col, any(bool(v.can_widen) for v in hits)))"),
 "R4_discovery_cached": (GE,
  "def _positional_columns(rdf):\n",
  "_CACHE = {}\n"
  "def _positional_columns(rdf):\n"
  "    key = tuple(rdf.columns)\n"
  "    if key not in _CACHE:\n"
  "        _CACHE[key] = _positional_columns_uncached(rdf)\n"
  "    return _CACHE[key]\n"
  "def _positional_columns_uncached(rdf):\n"),
 "R5_motif_search_keeps_arrays": (DF,
  "            search = self.drop(columns=[c for c, _ in _positional_columns(self)])\n",
  "            search = self\n"),
 "R5b_motif_arrays_cut_to_search_window": (DF,
  "        self = _apply_geometry(self, recentre, \"center_regions_on_tf_motif\")\n",
  "        self = _apply_geometry(self, recentre, \"center_regions_on_tf_motif\")\n"
  "        if \"fragment_array\" in self.columns:\n"
  "            from fragmentomics_tools.region import Region as _R\n"
  "            self[\"fragment_array\"] = [fa.region.intersect(_R(fa.region.chrom, int(qs), int(qe), fa.region.strand, ref=fa.region.ref)) and fa.subset_by_region(_R(fa.region.chrom, max(int(qs), fa.region.start), min(int(qe), fa.region.stop), fa.region.strand, ref=fa.region.ref)) or fa\n"
  "                for fa, qs, qe in zip(self[\"fragment_array\"], self[\"query_start\"], self[\"query_stop\"])]\n"),
 "R5c_motif_arrays_follow_search_window": (DF,
  "        self = _apply_geometry(self, recentre, \"center_regions_on_tf_motif\")\n",
  "        def to_query(frame):\n"
  "            frame = frame.copy()\n"
  "            frame[\"start\"] = frame[\"query_start\"]; frame[\"stop\"] = frame[\"query_stop\"]\n"
  "            return frame\n"
  "        self = recentre(_apply_geometry(self, to_query, \"center_regions_on_tf_motif\"))\n"),
 "R6_containment_strict_stop": (GE,
  "(new_stop <= old_stop[parent])", "(new_stop < old_stop[parent])"),
 "R6b_containment_ignores_start": (GE,
  "contained = (new_start >= old_start[parent]) & (new_stop <= old_stop[parent])",
  "contained = (new_stop <= old_stop[parent])"),
 "R7_discovery_first_value_only": (GE,
  "        values = rdf[col].tolist()\n",
  "        values = rdf[col].tolist()[:1]\n"),
 "R8_hook_region_without_ref": (GE,
  "    regions = list(out.iter_regions())\n",
  "    from fragmentomics_tools.region import Region\n"
  "    regions = [Region(r.contig, r.start, r.stop, None if r.strand in ('.', None) else r.strand) for r in out.itertuples()]\n"),
 "R9_no_protocol_guard": (GE,
  "            elif hasattr(v, \"on_resize\"):\n",
  "            elif False:\n"),
 "R10_bin_bypasses_layer2": (GE,
  "@_follows_annotations\ndef bin_regions_into_windows(", "def bin_regions_into_windows("),
 "R11_expand_bypasses_layer2": (GE,
  "@_follows_annotations\ndef expand_regions(", "def expand_regions("),
 "R12_resize_boundaries_bypasses_layer2": (GE,
  "@_follows_annotations\ndef _resize_region_boundaries(", "def _resize_region_boundaries("),
 "R13_resize_bypasses_layer2": (GE,
  "@_follows_annotations\ndef resize_regions(", "def resize_regions("),
 "R14_hook_noop": (GE,
  "            v.on_resize(r) if isinstance(v, PositionalAnnotation) else v\n",
  "            v\n"),
 "R15_liftover_checks_after_lift": (DF,
  "        columns = _positional_columns(self)\n        if columns:\n",
  "        columns = []\n        if columns:\n"),
}

_IMPL_MUTANTS = {"IMPL_" + k: v for k, v in _4A_II_MUTANTS.items()}

_4A_II_FIX_EXTRA = {
 "X1_fastpath_skips_mixed": (GE, '    "empty", "string",', '    "mixed", "empty", "string",'),
 "X2_fastpath_skips_all": (GE, "in _SCALAR_KINDS:\n", "is not None:\n"),
 "X3_no_reduce": (AN, "    def __reduce__(self):\n", "    def _unused_reduce(self):\n"),
 "X4_check_is_assert": (DF, "        if not self.has_fragment_array:\n            raise ValueError(\n", "        assert self.has_fragment_array, (\n"),
}

_4A_II_REVIEW_UNIT = (
    "test/test_region_dataframe_ops.py test/test_positional_annotation.py "
    "test/test_sdf_findings.py test/test_dataframe.py test/test_region.py "
    "test/test_interval_corner_cases.py -q -p no:cacheprovider "
    "--deselect test/test_region.py::test_get_one_hot_encoded_sequence"
)
_4A_II_FIX_UNIT = (
    "test/test_region_dataframe_ops.py test/test_positional_annotation.py "
    "test/test_sdf_findings.py test/test_dataframe.py test/test_region.py "
    "test/test_interval_corner_cases.py test/fragment_array/test_weight_callbacks.py -q -p no:cacheprovider "
    "--deselect test/test_region.py::test_get_one_hot_encoded_sequence"
)

# ===========================================================================
# Harness 4: ref_phase_review/mutants.py
# ===========================================================================
_REF_PHASE_REVIEW_MUTANTS = {
 "M1_finalize_noop": (DF, 'if method == "concat":\n            refs = []', 'if False:\n            refs = []'),
 "M2_finalize_first_two_only": (DF, "for obj in other.objs:\n                ref = getattr", "for obj in other.objs[:2]:\n                ref = getattr"),
 "M3_finalize_no_metadata_guard": (DF, 'ref = getattr(obj, "ref", None) if "ref" in getattr(\n                    obj, "_metadata", ()) else None', 'ref = getattr(obj, "ref", None)'),
 "M4_check_noop": (FA, "    expected = CONTIG_LENGTHS[ref]\n    found = fragments_h5.contig_lengths", "    return\n    expected = CONTIG_LENGTHS[ref]\n    found = fragments_h5.contig_lengths"),
 "M5_check_first_contig_only": (FA, "    for contig in contigs:\n        if contig in expected", "    for contig in list(contigs)[:1]:\n        if contig in expected"),
 "M6_live_handle_unchecked": (DF, "                h5 = frag_h5\n                key = (os.getpid(), id(frag_h5))", "                return frag_h5"),
 "M7_check_every_region": (DF, "            if key not in checked:", "            if True:"),
 "M8_from_h5_check_default_off": (FA, "check_ref: bool = True,", "check_ref: bool = False,"),
 "M9_live_key_constant": (DF, "key = (os.getpid(), id(frag_h5))", 'key = (os.getpid(), "live")'),
 "M10_parent_opens_before_fork": (DF, "        try:\n            if n_workers == 1:\n                res = [", "        for _p in pandas.unique(self[\"frag_h5\"]):\n            resolve_h5(_p)\n        try:\n            if n_workers == 1:\n                res = ["),
 "M11_midpoint0_old": (FA, "return self.region.length - 1 - offset if self.is_flipped else offset", "return offset"),
 "M12_intersect_drops_ref": (RG, "start=start, stop=stop, strand=strand, ref=self.ref", "start=start, stop=stop, strand=strand"),
 "M14_from_h5_checks_hg38": (FA, "check_fragments_h5_ref(fragments_h5, region.ref, [region.chrom])", 'check_fragments_h5_ref(fragments_h5, "hg38", [region.chrom])'),
 "M15_load_checks_hg38": (DF, "check_fragments_h5_ref(h5, self.ref, frame_contigs)", 'check_fragments_h5_ref(h5, "hg38", frame_contigs)'),
 "M16_center_on_summit_relabels": (GE, '    return rdf.drop(columns=["summit"])', '    out = rdf.drop(columns=["summit"]); out.ref = "hg38"; return out'),
 "M17_check_skips_if_any_absent": (FA, "        if contig in expected and contig in found and int(found[contig]) != int(expected[contig]):", "        if contig not in found:\n            return\n        if contig in expected and int(found[contig]) != int(expected[contig]):"),
 "M18_load_check_first_frame_contig_per_h5_rows": (DF, 'frame_contigs = list(pandas.unique(self["contig"]))', 'frame_contigs = list(pandas.unique(self["contig"]))[:1]'),
}
_REF_PHASE_REVIEW_ARGS = (
    "test/fragment_array/test_load_fragment_arrays_handle_reuse.py test/test_region_dataframe_ops.py "
    "fragmentomics_tools/region.py fragmentomics_tools/fragment_array/fragment_array.py "
    "--doctest-modules -q -p no:cacheprovider -x --no-header -rf"
)

# ===========================================================================
# Harness 5: ref_phase_review_r2/mutants_r2.py
# ===========================================================================
_REF_PHASE_REVIEW_R2_MUTANTS = {
 "M3_no_metadata_guard": (DF, 'ref = getattr(obj, "ref", None) if "ref" in getattr(\n            obj, "_metadata", ()) else None', 'ref = getattr(obj, "ref", None)'),
 "M9_live_key_constant": (DF, "key = (os.getpid(), id(frag_h5))", 'key = (os.getpid(), "live")'),
 "M17_check_stops_at_absent": (FA, "        if contig in expected and contig in found and int(found[contig]) != int(expected[contig]):", "        if contig not in found:\n            return\n        if contig in expected and int(found[contig]) != int(expected[contig]):"),
 "M11_pre615_formula": (FA, "        if not self.is_flipped:\n            return self.region.midpoint - self.region.start\n        site = self.region.flip_strand().midpoint\n        return self.region.stop - 1 - site", "        return self.region.midpoint - self.region.start"),
 "F1_615adc3_formula": (FA, "site = self.region.flip_strand().midpoint", "site = self.region.midpoint"),
 "F2_preprocess_drops_ref": (PP, '            strand=".",\n            ref=ref,\n        )', '            strand=".",\n        )'),
 "F4_na_guard_removed": (FA, '    if ref == "NA":\n        return\n    expected', '    expected'),
 "F11_and_reverted": (DF, "        _raise_if_mixed_refs([self, other])\n        return type(self)", "        for metadata_key in self._metadata:\n            if not self.__dict__[metadata_key] == other.__dict__[metadata_key]:\n                raise ValueError('x')\n        return type(self)"),
 "N1_concat_no_explicit_check": (DF, "        rdfs = list(rdfs)\n        _raise_if_mixed_refs(rdfs)\n", "        rdfs = list(rdfs)\n"),
 "N2_concat_type_of_obj0": (DF, '        first = next(\n            (r for r in rdfs if "ref" in getattr(r, "_metadata", ())), None)', '        first = rdfs[0] if rdfs else None'),
 "N3_and_no_explicit_check": (DF, "        _raise_if_mixed_refs([self, other])\n        return type(self)", "        return type(self)"),
 "N4_mid0_flipped_strandblind": (FA, "        site = self.region.flip_strand().midpoint\n", "        site = self.region.start + self.region.length // 2\n"),
 "N5_mid0_unflipped_strandblind": (FA, "        if not self.is_flipped:\n            return self.region.midpoint - self.region.start", "        if not self.is_flipped:\n            return self.region.length // 2"),
 "N6_na_guard_too_broad": (FA, '    if ref == "NA":\n        return', '    if ref in ("NA", "hg19"):\n        return'),
 "N7_on_resize_drops_ref": (FA, "        return self.subset_by_region(region)\n\n    def mask_overlapping", "        return self.subset_by_region(Region(region.chrom, region.start, region.stop, region.strand))\n\n    def mask_overlapping"),
 "N8_mixed_refs_ignores_first": (DF, "    for obj in objs:\n        ref = getattr", "    for obj in list(objs)[1:]:\n        ref = getattr"),
 "N9_capture_drops_oriented": (CAP, '"reindexed", "oriented"', '"reindexed"'),
}
_REF_PHASE_REVIEW_R2_ARGS = (
    "test/fragment_array/test_load_fragment_arrays_handle_reuse.py test/test_region_dataframe_ops.py "
    "tests/test_bg_e2e.py test/test_orientation_real_data.py fragmentomics_tools/region.py "
    "fragmentomics_tools/fragment_array/fragment_array.py fragmentomics_tools/dataframe.py "
    "--doctest-modules -q -p no:cacheprovider --no-header -rf"
)

# ===========================================================================
# Harness 6: ref_fix/mutants_fix.py
# (same M1-M18 as ref_phase_review, plus the fix agent's F1/F2/F4/F11)
# ===========================================================================
_REF_FIX_MUTANTS = dict(_REF_PHASE_REVIEW_MUTANTS)
_REF_FIX_MUTANTS.update({
 "F1_midpoint0_615adc3": (FA, "site = self.region.flip_strand().midpoint", "site = self.region.midpoint"),
 "F2_preprocess_drops_ref": (PP, '            strand=".",\n            ref=ref,\n        )', '            strand=".",\n        )'),
 "F4_na_guard_removed": (FA, '    if ref == "NA":\n        return\n    expected', '    expected'),
 "F11_and_reverted": (DF, "        _raise_if_mixed_refs([self, other])\n        return type(self)", "        for metadata_key in self._metadata:\n            if not self.__dict__[metadata_key] == other.__dict__[metadata_key]:\n                raise ValueError('x')\n        return type(self)"),
})
_REF_FIX_ARGS = (
    "test/fragment_array/test_load_fragment_arrays_handle_reuse.py test/test_region_dataframe_ops.py "
    "tests/test_bg_e2e.py fragmentomics_tools/region.py fragmentomics_tools/fragment_array/fragment_array.py "
    "--doctest-modules -q -p no:cacheprovider -x --no-header -rf"
)

# ===========================================================================
# Harness registry: name -> dict(mutants, pytest_args: list[str], timeout: int,
#                                 source: original harness path)
# ===========================================================================
_4A_II_TEST_ARGV = [
    "test/test_region_dataframe_ops.py", "test/test_positional_annotation.py",
    "-k", "EveryEntryPoint or Motif or Discovery or KeepRef or LiftOver or Hg19",
    "-q", "-p", "no:cacheprovider",
]

HARNESSES = {
    "4a_ii": dict(
        mutants=_4A_II_MUTANTS,
        pytest_args=_4A_II_TEST_ARGV,
        timeout=1200,
        source="4a_ii/mutants.py",
    ),
    "4a_ii_review": dict(
        mutants={**_R_MUTANTS, **_IMPL_MUTANTS},
        pytest_args=shlex.split(_4A_II_REVIEW_UNIT),
        timeout=3000,
        source="4a_ii_review/mutants_review.py",
    ),
    "4a_ii_fix": dict(
        mutants={**_R_MUTANTS, **_IMPL_MUTANTS, **_4A_II_FIX_EXTRA},
        pytest_args=shlex.split(_4A_II_FIX_UNIT),
        timeout=3000,
        source="4a_ii_fix/mutants_fix.py",
    ),
    "ref_phase_review": dict(
        mutants=_REF_PHASE_REVIEW_MUTANTS,
        pytest_args=shlex.split(_REF_PHASE_REVIEW_ARGS),
        timeout=900,
        source="ref_phase_review/mutants.py",
    ),
    "ref_phase_review_r2": dict(
        mutants=_REF_PHASE_REVIEW_R2_MUTANTS,
        pytest_args=shlex.split(_REF_PHASE_REVIEW_R2_ARGS),
        timeout=900,
        source="ref_phase_review_r2/mutants_r2.py",
    ),
    "ref_fix": dict(
        mutants=_REF_FIX_MUTANTS,
        pytest_args=shlex.split(_REF_FIX_ARGS),
        timeout=900,
        source="ref_fix/mutants_fix.py",
    ),
}


def verify_import_path(tree: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree)
    env["PATH"] = f"{PY_BIN_DIR}:{env.get('PATH', '')}"
    r = subprocess.run(
        [PY, "-c", "import fragmentomics_tools; print(fragmentomics_tools.__file__)"],
        cwd=tree, env=env, capture_output=True, text=True, timeout=60,
    )
    got = r.stdout.strip()
    want = str(tree / "fragmentomics_tools" / "__init__.py")
    if got != want:
        print(f"WARNING: import path check failed for {tree}: got {got!r}, want {want!r}",
              file=sys.stderr)
    else:
        print(f"import path OK for {tree}: {got}")


def apply_mutant(tree: Path, relpath: str, old: str, new: str):
    """Return (ok, note). ok=False means the anchor text wasn't found exactly
    once ('target-missing' / ambiguous) and no file was touched."""
    p = tree / relpath
    if not p.exists():
        return False, f"file does not exist: {relpath}"
    orig = p.read_text()
    n = orig.count(old)
    if n != 1:
        return False, f"anchor occurs {n} times in {relpath} (want 1)"
    p.write_text(orig.replace(old, new))
    return True, orig


def restore_mutant(tree: Path, relpath: str, orig: str):
    (tree / relpath).write_text(orig)


def run_pytest(tree: Path, argv, timeout: int):
    """Run pytest in `tree`. Returns (verdict, rc_or_None, tail, killing_test)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree)
    env["PATH"] = f"{PY_BIN_DIR}:{env.get('PATH', '')}"
    cmd = [PY, "-m", "pytest", *argv]
    try:
        r = subprocess.run(
            cmd, cwd=tree, env=env, capture_output=True, text=True,
            timeout=timeout, start_new_session=True,
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"")
        out = out.decode() if isinstance(out, bytes) else (out or "")
        return "error", None, f"HUNG: killed after {timeout}s", ""
    lines = (r.stdout or "").splitlines()
    failed = [l for l in lines if l.startswith("FAILED") or l.startswith("ERROR")]
    summary = [l for l in lines if ("passed" in l or "failed" in l or "error" in l) and "::" not in l]
    tail = summary[-1] if summary else (r.stderr.strip().splitlines() or [""])[-1][:300]
    killing_test = failed[0][:200] if failed else ""
    if r.returncode == 0:
        return "survived", 0, tail, ""
    if failed:
        return "killed", r.returncode, tail, killing_test
    # Non-zero return, but nothing recognisable failed: usage/collection error.
    return "error", r.returncode, tail, ""


def run_one(tree_root: Path, worker_tree: Path, harness: str, mutant_id: str, spec):
    relpath, old, new = spec["mutants"][mutant_id]
    ok, payload = apply_mutant(worker_tree, relpath, old, new)
    if not ok:
        return dict(harness=harness, mutant=mutant_id, status="target-missing",
                     test="", note=payload, rc="")
    orig = payload
    try:
        verdict, rc, tail, killing_test = run_pytest(worker_tree, spec["pytest_args"], spec["timeout"])
    finally:
        restore_mutant(worker_tree, relpath, orig)
    return dict(harness=harness, mutant=mutant_id, status=verdict,
                test=killing_test, note=tail, rc=("" if rc is None else rc))


def worker_loop(worker_tree: Path, jobs: "queue.Queue", results: list, lock: threading.Lock):
    while True:
        try:
            harness, mutant_id, spec = jobs.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        row = run_one(None, worker_tree, harness, mutant_id, spec)
        dt = time.time() - t0
        with lock:
            results.append(row)
            print(f"[{harness}] {mutant_id}: {row['status']} ({dt:.1f}s)", flush=True)
        jobs.task_done()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree", type=Path, help="plain directory (git archive export), not a worktree")
    ap.add_argument("--tsv", type=Path, required=True, help="output TSV path")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scratch-root", type=Path, default=None,
                     help="base dir for per-worker scratch copies (default: alongside --tsv)")
    ap.add_argument("--harness", action="append", default=None,
                     help="restrict to these harness names (repeatable)")
    ap.add_argument("--mutant", action="append", default=None,
                     help="restrict to these mutant ids (repeatable, applies within --harness)")
    ap.add_argument("--keep-scratch", action="store_true")
    args = ap.parse_args()

    tree = args.tree.resolve()
    if not tree.is_dir():
        sys.exit(f"not a directory: {tree}")
    if (tree / ".git").exists():
        sys.exit(f"refusing to run against a git working tree/worktree: {tree}")

    scratch_root = (args.scratch_root or (args.tsv.parent / "_scratch")).resolve()
    # A scratch root inside the tree makes copytree copy the scratch into
    # itself, once per nesting level, until the path length fails. The default
    # puts it beside the TSV, so this fires when both --tsv and --scratch-root
    # point inside the tree.
    if scratch_root == tree or tree in scratch_root.parents:
        sys.exit(
            f"--scratch-root must be outside the tree; got {scratch_root} "
            f"inside {tree}"
        )
    scratch_root.mkdir(parents=True, exist_ok=True)

    harness_names = args.harness or list(HARNESSES)
    jobs: "queue.Queue" = queue.Queue()
    for hname in harness_names:
        spec = HARNESSES[hname]
        mutant_ids = args.mutant or list(spec["mutants"])
        for mid in mutant_ids:
            if mid in spec["mutants"]:
                jobs.put((hname, mid, spec))
    n_jobs = jobs.qsize()
    print(f"{n_jobs} mutant runs queued across {len(harness_names)} harness(es), "
          f"{args.workers} worker(s)")

    n_workers = max(1, min(args.workers, n_jobs))
    worker_trees = []
    for i in range(n_workers):
        wt = scratch_root / f"worker_{i}"
        if wt.exists():
            shutil.rmtree(wt)
        shutil.copytree(tree, wt)
        verify_import_path(wt)
        worker_trees.append(wt)

    results: list = []
    lock = threading.Lock()
    threads = [
        threading.Thread(target=worker_loop, args=(worker_trees[i], jobs, results, lock))
        for i in range(n_workers)
    ]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done in {time.time() - t0:.1f}s")

    if not args.keep_scratch:
        for wt in worker_trees:
            shutil.rmtree(wt, ignore_errors=True)

    results.sort(key=lambda r: (r["harness"], r["mutant"]))
    with open(args.tsv, "w") as f:
        f.write("harness\tmutant\tstatus\ttest\trc\tnote\n")
        for r in results:
            f.write("\t".join(str(r[k]).replace("\t", " ").replace("\n", " ")
                               for k in ("harness", "mutant", "status", "test", "rc", "note")) + "\n")
    print(f"wrote {args.tsv}")


if __name__ == "__main__":
    main()
