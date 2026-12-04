# Test-assertion audit — Phase 4a-ii test files, `version_2` @ `a6bb29d`

Read-only audit. No repository file was edited. Source: `git archive version_2 | tar -x` into
`src/` here (HEAD `a6bb29d`; the 4a-ii merge is `6b11588`). Scratch mutant harness: `mutants.py`
(in-process monkeypatch, no file edits). Logs: `realdata_run.log`, `mutants_columns.log`.

**Premise:** Correct. The 4a-ii test files assert the intended behaviour almost everywhere. No
test validates a bug, and no test exercises a removed feature, other than tests that check the
feature is gone. Two Medium findings remain. One test is vacuous. Two design rules have no test.

## Runs

- [Verified] Unit set, `-m "not requires_real_data"`, the six files: **367 passed, 6 deselected**, 120 s.
- [Verified] Real data, `-m requires_real_data` on `test_orientation_real_data.py`: **6 passed**,
  including `test_single_path_matches_frozen_reference[method]` and `[free]` (`realdata_run.log`, EXIT 0).
  The frozen manifest was read only. It was not regenerated.
- [Verified] Mutants (`mutants.py`):

| Mutant | Tests run | Result |
|---|---|---|
| M1 `lift_over` always raises `AnnotationCannotFollowError` | lift_over tests in `test_sdf_findings`, `test_region_dataframe_ops` | 6 killed. **`TestLiftOverWithoutAnnotations::test_guard_does_not_fire_without_fragment_arrays` PASSED** |
| M2 refusal names the LAST offending row | `TestEveryEntryPointCarriesArrays`, `TestDiscovery*` (28) | **SURVIVED** (28 passed) |
| M3a containment runs, hook skipped, `center_on_summit` | `test_region_dataframe_ops` + `test_positional_annotation` (306) | **SURVIVED** |
| M3b same, `expand_regions` | same | killed (1) |
| M3c same, `center_regions_on_tf_motif` | same | killed (2) |
| M4 discovery returns only the first annotation column | + `test_sdf_findings` (319) | **SURVIVED** |
| M5 refusal uses the first column's `can_widen` for every column | same (319) | **SURVIVED** |

## Findings

| # | File | Test | Sev | Wrong or missing assertion | Intended behaviour (source) | Fix |
|---|---|---|---|---|---|---|
| A1 | `test/test_sdf_findings.py:202` | `TestLiftOverWithoutAnnotations::test_guard_does_not_fire_without_fragment_arrays` | **Medium** | [Verified] Vacuous. It catches every `Exception` and asserts `"fragment array" not in str(e)`. The 4a-ii refusal text is `"lift_over: column 'fragment_array' holds positional annotations …"` (`annotation.py:77-81`, `dataframe.py:887-891`). That text has an underscore, not a space. So the test passes when the guard fires on an unannotated frame (mutant M1). Other tests kill M1, so the suite is covered, but this test guards nothing. | `lift_over` refuses only when a positional annotation is attached (design "2.0.0: refuse"; reconciliation.diff +436). A frame with no annotation must lift. | Call `srdf.lift_over("hg38")` with no `try`, and assert `out.ref == "hg38"` and `len(out) == 2`. The chain is present: `test_lift_over_changes_ref` and `test_non_positional_object_column_does_not_block` lift hg19→hg38 in the same environment. At minimum, assert `not isinstance(e, AnnotationCannotFollowError)`. |
| A2 | `test/test_region_dataframe_ops.py` | (missing) | **Medium** | [Verified] No test puts two annotation columns in one frame. Mutant M4 (only the first column is checked and hooked) and M5 (the first column's `can_widen` decides for all) survive all 319 tests. | Rule 1: discovery collects *every* column that satisfies the protocol. Rule 3: hooks are independent per column. Step 3 of the reconciled design: every annotation column that cannot widen refuses (reconciliation.diff +372-395; design lines 520-543). The protocol exists so a second positional annotation needs no new code (design 330-334). | Add two tests on `mixed_srdf_with_arrays()` plus a `track` column. (a) A contained `truncate_regions` makes both columns follow: `_assert_arrays_follow` for `fragment_array`, and `_Track.calls` length 6. (b) A widening `expand_regions(5, 6)` with `track` = `_WideTrack` raises `AnnotationCannotFollowError` with `e.value.column == "fragment_array"`. Repeat (b) with the column order swapped. |
| A3 | `test/test_region_dataframe_ops.py:1519` | `test_error_names_method_and_first_offending_row` | Low | [Verified] Only one row offends, so "first" is not discriminated (mutant M2 survives). The comment says the output is `12999-13102`, but the test asserts only the input span `13000-13101`. Review r1 noted the single offender but no change followed. | The refusal names "the column, the method, and the first offending row" (reconciliation.diff +389-390). | Widen rows 3 AND 5. Assert `"output row 3 (index 0)"` in the message and `"index 2"` not in it. Assert the output span `12999-13102` too. Compare `test_refusal_names_first_bad_row` (line 769), which does this correctly for binning. |
| A4 | `test/test_region_dataframe_ops.py:1493` | (missing; `test_contained_move_follows[center_on_summit]`) | Low | [Verified] The `center_on_summit` "follow" case is an identity move (summit already on the D14 site). The arrays are therefore equal whether or not the hook runs. Mutant M3a (containment runs, hook skipped, `center_on_summit` only) survives 306 tests. A same-length move always leaves the span, so a `can_widen=False` annotation cannot observe the hook here. A `can_widen=True` one can. `expand_regions` has that test (`test_can_widen_annotation_follows_a_widening`), and M3b is killed. | All seven entry points run the hook with each row's new region (design 480-484; reconciliation.diff +393-395). | Add `_rdf_with_track(_WideTrack)` with off-centre summits (`_with_summit`) through `center_on_summit()`. Assert 6 calls, and each `t.region` equals the moved row's `Region`, strand and ref included. |
| A5 | `test/test_region_dataframe_ops.py:1618` | `TestMotifRecentringThroughLayer2` | Low | [Verified] Strand rewriting is tested for two cases only: strandless→`+` (follow) and `+`→`-` (refuse). `_uniform_strands` never gives a strandless row `-`. No row goes `-`→`+`. | "a `+`/`-` flip makes `intersect` return `None`, so the subset raises; a strandless array takes the new row's strand" (design 466-472). | In `test_contained_recentre_follows_with_new_strand`, give the two strandless rows `+` and `-` motifs. In `test_strand_flip_is_refused_by_subset_by_region`, add a `-` row with a `+` motif. |
| A6 | `test/test_region_dataframe_ops.py` | (missing) | Low | [Verified] Discovery skips a column whose values are all non-annotation objects. This is tested for `lift_over` only (`test_non_positional_object_column_does_not_block`). No geometry test runs an SRDF whose `fragment_array` column holds ndarrays (the shape `test_detach_h5.py` and `test_sdf_findings.py` use). Before 4a-ii the overrides raised on this frame. | F10(a): a non-annotation value passes through unchanged (CHANGES.md row 4; reconciliation.diff +395). | Add `resize_regions(50)` on an SRDF whose `fragment_array` holds `np.zeros(3)`. Assert the ndarrays are the same objects in the output. |
| A7 | `test/test_region_dataframe_ops.py:1426` | `_expected_arrays` / `_assert_arrays_follow` | Info | [Verified] The oracle calls production `subset_by_region`. It proves the right parent, region, strand and ref reach the hook. It cannot catch a subset arithmetic error. That gap is closed elsewhere by independent oracles: `test_srdf_bin_overlapping_windows_fragment_content` (raw-array filter with the straddle branch), `test_on_resize_narrows_to_the_new_region` (hand values), and the frozen manifest. Review r1 §Mutation recorded this. | — | None. Keep the independent oracles; do not delete them as redundant. |
| A8 | `test/test_region_dataframe_ops.py:214` | `TestCenterOnSummit::test_does_not_mutate_self_by_default` | Info | [Verified] The name says "by default". `inplace` is gone, so there is no non-default. The assertion is correct. | `inplace` dropped from the geometry family (design 191-200). | Rename to `test_does_not_mutate_self`. |
| A9 | `test/test_orientation_real_data.py:391` | `test_single_path_matches_frozen_reference` | Info | [Verified] The comparison drops the `op == "input"` rows (h5 and BED provenance). If the EFS input changes, the test fails as a digest diff, not as "input changed". The pre-4a-ii override test compared them. Also, the manifest has no containment-refusal rows and is hg38-only with unique indexes (review r1 F11). It is evidence for subset content, not for ref, strand or containment. | — | Optional: compare `cap.input_provenance()` against the manifest's `input` rows in a separate assertion with its own message. |

Out of 4a-ii scope, seen in passing (pre-existing, Info): `test_sdf_findings.py:94`
`test_n_column_assertion_fires_before_groupby` says "we verify by counting" but only checks that it
raises; an assertion inside the per-group function passes it too. `test_region_dataframe_ops.py:110`
pins `""` as the "no overlaps" value of a list-valued column, an implementation sentinel.

## Coverage of the seven entry points × {follow, refuse}

| Entry point | Follow | Refuse (containment) | Flipped-array refusal |
|---|---|---|---|
| `expand_regions` | identity `(0,0)`; non-trivial via `_WideTrack(5,6)` | `(0,1)`: right edge off by one | yes |
| `resize_regions` | per-row shrink; discard (row 0 and middle row) | row 3 widened by 2 | frozen manifest |
| `_resize_region_boundaries` | `left=4, right=-5`, strand-aware | `left=-1`: left edge off by one | frozen manifest |
| `bin_regions_into_windows` | yes, 76 windows per parent; duplicated-index bin→truncate | N/A: windows tile inside the parent | frozen manifest |
| `truncate_regions` | yes; free function too; `_Track` | N/A: only shrinks | frozen manifest |
| `center_on_summit` | identity only (A4) | summit at `start+7` (partial-overlap shift) | yes |
| `center_regions_on_tf_motif` | yes, odd and even L, strand rewrite | disjoint (offset 0, width 140); strand flip via hook | yes |

[Verified] Containment edges covered: equal bounds accepted; right +1 refused; left −1 refused;
same-length shift refused; disjoint refused; one offending row among six; dropped rows; duplicated
rows; duplicated input index (parent by position); `None` and `int` in row 0; mixed
`can_widen` types in one column; refusal before any hook (`calls == []`); caller frame and array
identity untouched after every refusal. Not covered: two annotation columns (A2); a frame whose
rows all discard (F10(c), cosmetic).

## Per-file verdicts

| File | Verdict |
|---|---|
| `test/test_region_dataframe_ops.py` | **Sound.** The 4a-ii block (lines 1413-1809) derives its expected values from hand-computed coordinates, label-based parent lookup independent of the production position lookup, and metamorphic checks (hg19 tail vs upstream bytes). No test asserts a bug or a removed feature. The refusal tests check type, column, method and frame identity. Gaps: A2 (Medium), A3-A6 (Low). |
| `test/test_positional_annotation.py` | **Sound.** `can_widen` rename, protocol membership, P1 refusal and the pickle/`parallel_apply` crossing all match the design and review F2. `test_on_resize_narrows_to_the_new_region` uses hand values. No findings. |
| `test/test_orientation_real_data.py` | **Sound.** The deleted override differential and inplace tests were required deletions (the override path and `inplace` are gone). The cross-process test is restored (review F1). The frozen reference is compared, not regenerated, by both paths, and it passed here. Info A9 only. |
| `test/test_sdf_findings.py` | **One vacuous test (A1, Medium).** The two deleted tests keyed on the column name and the old message. Their deletion is correct: an ndarray column named `fragment_array` must not refuse. |
| `test/test_detach_h5.py` | **No 4a-ii change.** [Verified] The `6b11588` merge stat does not list this file. Its fixtures store ndarrays under `fragment_array`. That stays valid because discovery is by protocol. No findings. |
| `test/fragment_array/test_weight_callbacks.py` (4a-ii part) | **Sound.** `test_without_fragment_arrays_raises_even_under_O` asserts a `ValueError` under `-O` that names `attach_fragment_arrays(`, per review F4. It sets `cwd` and `PYTHONPATH`, which closes review r2 N1. No findings. |

## Grade: **A−**

For: [Verified] every assertion I checked derives from the design or an independent oracle;
the removed features (`inplace`, overrides, `mode`, `shrink_only`) appear only as "is gone"
checks; the frozen reference passes through both paths without regeneration; 367 + 6 targeted
tests pass.
Against: [Verified] one test is vacuous against the 4a-ii message (A1); the multi-column half of
rules 1 and 3 has no test, and two mutants survive the whole unit set (A2); the "first offender"
and `center_on_summit` hook claims are not discriminated (A3, A4).
A1 and A2 move it to A.
