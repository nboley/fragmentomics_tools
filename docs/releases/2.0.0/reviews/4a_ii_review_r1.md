# Phase 4a-ii implementation review — `version_2-4a-ii` @ `8737d19`

Reviewer: implementation-review agent, 2026-12-04. Scope: `git diff 734b267..8737d19`
(`34c18cc`, `d8aa783`, `8737d19`). Evidence and scratch:
`/efs/analytics/nathanboley/em_evidence/version_2/4a_ii_review/`.

**Your premise is mostly correct, with one exception.** The implementation follows the approved contract. The
single path reproduces the frozen manifest byte-for-byte. One test deletion is
unapproved and undeclared: `TestOrientationCrossProcessDeterminism`. Nothing
blocked keeping it. It passes at `8737d19` when restored.

**Grade: B+.** A- after F1 (restore one test) and F2 (a few lines in
`annotation.py`). The code itself is A- quality.

The worktree was restored after every mutant. Final `git status --short` is empty.
HEAD is `8737d19` and the tracked tree is clean. Nothing was committed or pushed. The manifest
is unchanged (`git diff --stat 734b267 8737d19 -- test/fixtures/` is empty).

---

## 1. Findings

| ID | Sev | File:Line | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| F1 | **High** | `test/test_orientation_real_data.py` (class deleted in `d8aa783`) | [Verified] `TestOrientationCrossProcessDeterminism::test_two_subprocesses_agree` was deleted. It is not on the owner's deletion list. The `d8aa783` commit message lists every other deletion but not this one. The test runs `capture()` (the orientation manifest) in two fresh processes, with no `PYTHONHASHSEED`. It references no override code. | `git show d8aa783 -- test/test_orientation_real_data.py` (1 hit). Its body, run against a clean archive of `8737d19`, gives **IDENTICAL across 2 processes**, 469 lines (`xproc.log`). | Restore the class verbatim. It needs no change for the single path. |
| F2 | Medium | `fragmentomics_tools/annotation.py:69` | [Verified] `AnnotationCannotFollowError` cannot be pickled and unpickled. `__init__(column, method, detail)` passes only the message to `super()`, so unpickling calls `cls(message)`. That raises `TypeError: missing 2 required positional arguments`. Inside `parallel_apply` (a fork `ProcessPoolExecutor`) the typed refusal becomes **`BrokenProcessPool: A process … terminated abruptly`**. Inside a plain `multiprocessing.Pool`, the result handler dies and `get()` **hangs**. | `pickle_probe.log`, `ppe_probe.log` (BrokenProcessPool), `pool_probe.log` (HUNG at the 20 s timeout). | Add `self.detail = detail` and `def __reduce__(self): return (type(self), (self.column, self.method, self.detail))`. Add a pickle round-trip test. |
| F3 | Medium | `fragmentomics_tools/geometry.py:45-71, 83` | [Verified] Frames with no annotation now pay a discovery scan on every geometry call. `.tolist()` and `map(type)` run over every object-dtype column, so the cost is O(rows × object columns). The requirement was "must cost nothing extra". | See §4: plain 100k `resize_regions` 49-51 → 70-73 ms (+43%). `truncate_regions` 25-26 → 44-47 ms (+75%). With 2 extra string columns, +35 ms. | Report only, as instructed. One cheap option: skip a column when `pd.api.types.infer_dtype(col, skipna=True)` returns `"string"` (C-level). |
| F4 | Medium (pre-existing) | `fragmentomics_tools/dataframe.py:1393-1397` | [Verified] `_check_has_fragment_array` is a bare `assert` on user input. `python -O` strips it, which is the class of defect this branch converts to `raise`. It guards contract item 7 (`set_fragment_array_weights`, `dataframe.py:1600`). The message also names `attach_fragment_array(...)`. That method does not exist; the real one is `attach_fragment_arrays`. | Read at `8737d19`. | Change it to `raise ValueError(...)` and correct the method name. |
| F5 | Low | `fragmentomics_tools/geometry.py:95` / tests | [Verified] Test gap: no test runs a geometry op on an annotated frame whose **input** index has duplicates, for example binning and then truncating. Mutant R1 looks up the parent by the new frame's index label. It survives every unit test and the frozen reference. The production code is correct: carrying the position works (`probe_diff.txt`: `srdf_dup_index/truncate` gives the same output at both commits). | `mutants_unit.log`, `mutants_realdata.log` (R1 SURVIVED). | Add `srdf.bin_regions_into_windows(25).truncate_regions(2, 3)` to `TestEveryEntryPointCarriesArrays`. Build the expected values positionally, not with `_expected_arrays`, which also looks up by label. |
| F6 | Low | `test/test_orientation_real_data.py` (manifest) | [Verified] Oriented-input refusal is pinned for 4 of the 7 entry points: `resize_regions`, `bin` (as a composition), `truncate_regions` and `_resize_region_boundaries`. It is not pinned for `expand_regions`, `center_on_summit` or the motif re-centring. All 7 reach the same `on_resize`, so only a bypass of one entry point would slip through. | Manifest `oriented/refused` rows: 8 ops, 4 distinct entry points. `grep is_flipped test/test_region_dataframe_ops.py`: no layer-2 refusal test. | Add a parametrised unit test with flipped arrays through `expand_regions(0,0)`, `center_on_summit` (summit already centred) and `_motif`. |
| F7 | Low | `fragmentomics_tools/geometry.py:57-70` | [Verified] Two discovery mutants survive: R3b (`all`→`any` for a column that mixes annotation types) and R7 (inspect only the first value of a column). No fixture has a mixed-type column or a partly-`None` column. | `mutants_unit.log`. | Add one test where row 0 of `fragment_array` is `None`. Optionally add a two-type column with one `can_widen=True` type and one `False` type. |
| F8 | Low | `test/test_region_dataframe_ops.py:1002` | [Verified] `assert "can not expand" not in msg` is now vacuous. That message no longer exists anywhere in production code. | `grep "can not expand"`. | Assert `not isinstance(exc.value, AnnotationCannotFollowError)` instead. |
| F9 | Low | `test/test_sdf_findings.py:192-193` | [Verified] Leftover code: `_srdf(with_fragment_arrays)` with `assert not with_fragment_arrays`. The parameter is dead. | Read. | Remove the parameter. |
| F10 | Low | `fragmentomics_tools/geometry.py:84-85, 118-122` | [Verified] Undeclared behaviour changes, all consistent with protocol discovery. The commit messages do not mention them. (a) An SRDF whose `fragment_array` column holds `None` or non-annotation values used to raise `AttributeError` on shrink and "can not expand" on expand. Now those rows pass through untouched. (b) A plain `RegionDataFrame` with a `RegionFragmentArray` column under any name now follows or refuses. Before 4a-ii it left the arrays stale. (c) On an empty output, the `fragment_array` dtype is `object` when the input was empty but `float64` when discard removed every row. Before 4a-ii it was `float64` in both cases. | `probe_diff.txt`, `probe_empty.py` output. | Record (a) and (b) in the design doc. (c) is cosmetic. |
| F11 | Info | `test/test_orientation_real_data.py` (manifest) | [Verified] The frozen reference cannot constrain three things. Its data is all hg38, with unique indexes, and every op shrinks. So R8 (hook region without ref), IMPL_M3 (hook region without strand) and R1 survive it. The old overrides passed no strand, and `intersect` keeps the array's own strand, so passing strand or not makes no difference there. The manifest has **no containment-refusal rows**: its 8 refusals all come from P1. Unit tests kill R8 and M3. | `mutants_realdata.log`. | None needed. Do not cite the manifest as evidence for ref, strand or containment. |

No Critical findings. Stale-reference check: no live code references the removed
`inplace`, `shrink_only`, the overrides or `mode=`. The remaining hits are `sort(inplace=)`, which is
unrelated, and the in-repo `docs/pending/dataframe_layering_design.md` (§6).

## 2. Deleted-test coverage (`make test` 1718 → 1716, reconciled by id)

[Verified] I collected the ids with `make test PYTEST_ARGS="… --collect-only"` at `8737d19`
(`ids_after.txt`, 1716). I compared them with the implementer's `ids_before.txt`
(1718): **52 removed, 50 added**. 1718 − 52 + 50 = 1716. The realdata subset matches the EM's
count: 45 removed and 2 added.

| Deleted (count) | What it covered | Covered now by | Status |
|---|---|---|---|
| `TestOnResizeMatchesSrdfOverrides::test_hook_path_equals_override_path` (24) | Hook path = override path, all RFA fields, real data, plain/weighted/reindexed | `TestSrdfFrozenReference::test_single_path_matches_frozen_reference[method,free]`, against the frozen override output. I verified it independently (§3) | Covered |
| `…::test_oriented_input_is_refused_by_both_paths` (8) | P1 refusal on flipped arrays, 8 ops | The manifest's 8 `oriented/refused` rows (the message is digested) | Covered for 4 of 7 entry points (F6) |
| `…::test_inplace_keeps_callers_frame_in_sync` (6) | `inplace=True` keeps the caller's frame in sync | `inplace` was removed. `TestGeometryFamilyHasNoInplace` (11) checks that it is rejected and that the frame is unchanged | Approved deletion |
| `…::test_discard_invalid_resizes_near_contig_end` (1) | Real data: discard drops a non-final row, and the arrays stay aligned | `test_discard_drops_a_row_and_keeps_alignment` (synthetic, drops row 0 near the chr1 **start**) | Logic covered. The real-data side and the contig **end** case are lost (Low; the mask is symmetric) |
| `TestOverrideRefusals` (3) | expand(10,10), expand(0,0), and widening resize refused with the frame untouched | `test_out_of_span_move_refused_before_any_change[expand_regions, resize_regions, …]`. expand(0,0) is now a no-op by design and is pinned by `test_contained_move_follows[expand_regions]` | Covered on synthetic data |
| `TestSrdfFrozenReference` override + hook (2) | Both paths against the manifest | `test_single_path_matches_frozen_reference[method,free]` (2) | Covered |
| **`TestOrientationCrossProcessDeterminism::test_two_subprocesses_agree` (1)** | Orientation digests are stable across processes | Only partly covered: `TestOrientationManifestStillDescribesReality` runs in one process per run, so it catches hash-order effects only by chance | **LOST, unapproved, undeclared (F1)** |
| `TestDiscovery::test_shrink_only_is_readable_on_the_class` | Flag is a class attribute | `test_can_widen_is_false_on_the_class` | Renamed |
| `TestHg19ContigEnd::…[hook_resize_regions]` | Hook path at the hg19 tail | `…[free_resize_regions]`, `…[expand_regions_zero]` | Renamed |
| `TestResizeBoundaryConditions::test_discard_does_not_corrupt_self` | `inplace` + discard | — (`inplace` was removed) | Approved |
| `test_bypass_leaves_fragment_arrays_stale` | That the free function bypasses the coupling | `test_free_functions_take_the_same_path`, `[free]` frozen reference, M5c | Approved |
| `test_sdf_findings::…test_raises_when_fragment_arrays_attached`, `…test_error_names_the_remedy` | lift_over refusal keyed on the column name | `TestLiftOverRefusesPositionalAnnotations` (4) | Not on the list but declared. These tests would now be wrong, because ndarrays stored under that name must not refuse |
| `test_sdf_findings::TestLiftOverRefusesAttachedFragmentArrays::test_guard_does_not_fire_without_fragment_arrays` | — | `TestLiftOverWithoutAnnotations::…` (class renamed) | Renamed |

Answers to the three specific questions:
- **(a)** [Verified] I found no reason to delete the cross-process test. It tests the orientation
  `capture()`, not the SRDF differential. Its body passes unchanged at `8737d19`.
  It does not need a rewrite. Restore it verbatim. (The single path adds no hash-ordered iteration:
  `dict(zip(map(type, …)))` preserves insertion order.)
- **(b)** [Verified] Discard alignment is covered on synthetic data near a contig start. Real data
  and the contig-end case are gone. Low risk: `_valid_regions_mask` and `resize_regions`'s `ok`
  mask treat both ends the same way.
- **(c)** [Verified] The manifest's 8 oriented rows cover 4 distinct entry points, not 7 (F6).

## 3. Single path vs frozen manifest — independent verification

[Verified] `verify_manifest.py` runs against a clean `git archive` of `8737d19`, not the
worktree that the mutants edit (`verify_manifest.log`):
1. **All six manifest columns** (op, dataset, n, sha256_16, status, **note**) are equal for the
   `method` path (909/909 rows) and the `free` path (909/909 rows). This is stricter than the
   test's `SRDF_COMPARE_KEYS`. It includes the 8 refusal rows.
2. `method` and `free` give equal frames on every column, index and dtype, and every RFA field matches.
3. A semantic check that uses neither layer 2 nor the capture digests: each of **900 output rows
   (58,419 fragments)** equals `parent.subset_by_region(row)`, field by field, with dense pileups.
   The parent is looked up by label. Carried column dtypes equal the input dtypes.

## Mutation table

I applied each mutant alone and ran it through `make test PYTEST_ARGS=…`. The worktree was restored with
`git checkout -- fragmentomics_tools` after each run. Unit set: `test_region_dataframe_ops`, `test_positional_annotation`,
`test_sdf_findings`, `test_dataframe`, `test_region`, `test_interval_corner_cases`
(523 tests; the missing-data `test_get_one_hot_encoded_sequence` is deselected). Realdata set:
`TestSrdfFrozenReference` with `--realdata`. Logs: `mutants_unit.log`, `mutants_r5c.log`,
`mutants_realdata.log`; harness: `mutants_review.py`.

| Mutant | Unit | Frozen ref | Note |
|---|---|---|---|
| IMPL M1 containment per row, after transform | KILLED (2) | — | |
| IMPL M2 discovery by `has_fragment_array` | KILLED (7) | — | |
| IMPL M3 hook region without strand | KILLED (2) | **SURVIVED** | Manifest cannot see strand (F11) |
| IMPL M4 lift_over keyed on column name | KILLED (3) | — | |
| IMPL M5a center_on_summit bypasses layer 2 | KILLED (1) | — | Single killer |
| IMPL M5b motif bypasses layer 2 | KILLED (4) | — | |
| IMPL M5c truncate bypasses layer 2 | KILLED (7) | — | |
| R1 parent looked up by the NEW frame's index label | **SURVIVED** | **SURVIVED** | No duplicate-input-index fixture (F5) |
| R1b parent = output row position | KILLED (6) | — | |
| R2 refusal raised after hooks ran | KILLED (2) | — | |
| R3 `can_widen=True` refused | KILLED (1) | — | Single killer |
| R3b `all`→`any` on a mixed-type column | **SURVIVED** | **SURVIVED** | No mixed-type column (F7) |
| R4 discovery cached by column tuple | KILLED (2) | — | [Inferred] Both killers rely on an EARLIER test that used the same column set. No single test calls twice on one column set with different values, so the kill depends on test order |
| R5 motif search window keeps the arrays | KILLED (1) | — | Killed by the method name in the error |
| R5b my first "arrays cut to search window" | SURVIVED | — | **Equivalent mutant** (the cut contains the final region). Replaced by R5c |
| R5c arrays follow the search window, then coordinates move | KILLED (3) | — | |
| R6 containment `<` on stop | KILLED (21) | KILLED | |
| R6b containment ignores start | KILLED (3) | — | |
| R7 discovery reads only the first value | **SURVIVED** | — | No partly-`None` column (F7) |
| R8 hook region without ref | KILLED (17) | **SURVIVED** | hg19 unit tests kill it. The manifest is hg38-only |
| R9 protocol guard removed | KILLED (1) | — | |
| R10–R13 bin / expand / `_resize_region_boundaries` / resize bypass layer 2 | KILLED (4/3/2/5) | — | |
| R14 hook no-op | KILLED (17) | KILLED | |
| R15 lift_over check removed | KILLED (3) | — | |

What each new test's fixture does NOT constrain: the mixed fixture has a unique index, a single
ref per test, and one annotation type per column. It has no `None` rows and no flipped arrays, and each array holds 3 fragments.
`_expected_arrays` shares two things with production: it looks up the parent by label and it calls
`subset_by_region`. So it proves that the right parent and region were chosen, not that the subset is correct.
`test_positional_annotation` and the manifest pin subset correctness. The "contained" cases for
`center_on_summit` and `expand_regions` are identity moves. That is the only contained centring there is,
because a same-length shift always leaves the span. The refusal-message test has exactly one offending row,
so "first offender" is pinned only by the row-3 index.

## 4. Performance

[Verified] `bench.py` ran on clean archives of both commits, alternating, two rounds each
(`bench.log`). Times are best-of-N in ms.

| Case | `734b267` | `8737d19` | Change |
|---|---|---|---|
| Plain RDF 100k, `resize_regions(1024)` | 49.2 / 50.7 | 70.4 / 73.0 | **+~43% (+21 ms)** |
| Plain RDF 100k, `truncate_regions(10,10)` | 26.3 / 25.3 | 43.7 / 46.8 | **+~75% (+19 ms)** |
| Plain RDF 100k + 2 string cols, `resize_regions` | 73.9 / 78.7 | 111.0 / 113.9 | +~47% (+36 ms) |
| SRDF 1000 regions × 300 frags, `resize_regions(1024)` | 708 / 737 | 565 / 559 | **−~22%** |
| SRDF 1000, `truncate_regions(10,10)` | 687 / 777 | 546 / 545 | −~25% |
| SRDF 1000, no arrays, `resize_regions` | 6.8 / 7.3 | 7.4 / 7.8 | +~7% |
| `subset_by_region` ×1000 alone | — | 489 / 480 | **~86% of SRDF resize time** (the deferred note says ~76%; it is higher now because the overhead around it shrank) |

SRDF calls with arrays got faster. The overrides' `tqdm` and `iter_region_row` loop are gone. Plain
frames got slower in proportion to rows × object columns (F3). No optimisation was attempted.

## 5. Grade: **B+** (A- once F1 and F2 are fixed)

For A-:
- [Verified] All 9 contract items are present. The `can_widen` ClassVar defaults to False. The on_resize-but-not-protocol
  guard raises `TypeError`. Layer 2 does snapshot → compute → containment → refuse → hook, with an up-front
  typed refusal and no per-method predicate. The hook gets `iter_regions` regions with strand and
  ref. There are 7 entry points through one decorator plus the explicit motif call, and the 4 overrides are deleted. `inplace` is
  gone. `lift_over` refuses on any annotation. The `set_fragment_array_weights` precondition is kept.
  No public helper was added.
- [Verified] The manifest is reproduced byte-for-byte through both paths, and an independent check confirms it.
- [Verified] 23 of 27 mutants on the unit set are killed. The survivors are R1, R3b, R7, and R5b, which is equivalent. Every implementer mutant is still killed.
- [Verified] The ref rule holds through all 7 entry points on hg19 (`REF_PRESERVING_OPS`). D14 logic is
  untouched (`center_on_summit` and `resize_regions` still use `Region.get_resize_starts`). Probes show
  no output change on plain RDF for 20 cases (`probe_diff.txt`).
- The code is small and readable. The parent position is carried through compute, which is the right call after binning.

Against it:
- [Verified] F1: a guard test was deleted outside the owner's approved list and left out of the commit message.
  Under the owner's directive this is a process failure, and it is the only High.
- [Verified] F2: the new public exception cannot pass through a process boundary, and in a plain `Pool` it causes a hang. This suite treats hangs as its worst failure mode.
- [Verified] F3: plain-frame overhead, against the "cost nothing extra" requirement.

**`expand_regions(0, 0)` no-op:** [Inferred] This is consistent with the contract. Rule 2 is "the structural
containment check … not a per-operation predicate", and expand(0,0) is contained. Refusing it
would need exactly the per-method predicate the owner rejected. The deletion of `TestOverrideRefusals`
was approved.

**Goal alignment:** [Inferred] Nothing is over-built. `_follows_annotations` and the `_shift_boundaries` split
are the minimum needed to stop decorated functions calling each other. Under-built: only the pickle support in F2.

## 6. Design divergences (for design reconciliation)

| ID | Design says | Code does | Recommendation |
|---|---|---|---|
| D1 | Containment: "parent looked up **by index**" | It looks up the parent by **position**, carried through compute as `__geometry_parent_pos__` (`geometry.py:91,95`) | Update the doc. Position is correct when the index is duplicated; lookup by label is not (R1) |
| D2 | Order: snapshot → compute → **discover** → … | It discovers **first** (`geometry.py:83`), so frames with no annotation skip the rest | Update the doc. This is benign, but it is also why F3's cost lands on every call |
| D3 | Rule 2: refusal up front | That holds for containment. P1 (flipped) and the motif strand flip are refused **inside** the hook loop, as plain `ValueError`, after earlier rows' `on_resize` ran on the copy. The caller's frame is unchanged | State in the doc that only containment is up front and typed. Hook-level refusals rely on rule 3 (pure hooks) |
| D4 | — | Undeclared changes in F10 (a), (b) | Record them |
| D5 | In-repo `docs/pending/dataframe_layering_design.md` | Still says `shrink_only`, "GATE SHUT", and describes the overrides | The docs phase owns this. The worktree's `CLAUDE.md` also says "through every SRDF geometry override" in the `subset_by_region` trap. That is historical, but it needs a note |
