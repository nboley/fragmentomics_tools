# Review: `version_2-intervals-b` (`02350b2..e78abd4`)

**Grade: B+.** No Critical or High findings. Three Medium findings block A-.
Each fix is small (about 15 lines in total). With F1-F3 fixed, the grade is A.

The core claims hold:

- [Verified] M3 matches live `bedtools merge -s` / `cluster -s` in 1800 of 1800 comparisons, on 300 seeded random `+`/`-`/`.` frames with forced book-ended rows, at `-d 0`, `-d 5` and `-d -1` (= `min_dist=None`). The same probe gives 1662 mismatches at `02350b2`. Logs: `m3_bedtools_e78.log`, `m3_bedtools_base.log`, script `probe_m3.py`.
- [Verified] `merge(same_strand=False)` and `cluster(same_strand=False)` do not change. The test covers 900 cases each (300 frames x `min_dist` in {0, 5, None}) at base and at e78abd4, and 0 differ. Script: `probe_m3.py dump`.
- [Verified] There is no design record of a deliberate divergence for M3. A grep of `docs/`, `CHANGELOG.md`, `API_DOCUMENTATION.md` and `README.md` at `02350b2` finds no rule for `.` rows under `merge`/`cluster`. The two commits that wrote the "own cluster" code (`7856498`, `c9f5f38`) give no reason for it. The only design rule (`interval_api_design.md:270-278, 519-522`) covers matching operations.
- [Verified] The ref rule still raises for two ref-carrying frames with different refs. It raises in `overlap_indices`, `overlaps`, `nearest` and two-frame `cluster`, in both argument orders, and also when one frame is empty. Log: `probe_shapes_e78.log` ("--- ref rule").
- [Verified] Red/green. The new tests run against `02350b2` code give 41 failed / 190 passed (`red_base.log`). Every fix (M3, M6, M7) has failing tests at base. At e78abd4, `test_interval_inputs`, `test_bedtools_equivalence`, `test_interval_corner_cases`, `test_interval_real_data` and `test_dataframe` with `--bedtools` give 298 passed (`green_e78.log`).
- [Verified, agent evidence, not re-run by me] `make test`: 2 failed / 1782 passed / 3 skipped at the branch tip, against 2 / 1713 / 3 at `02350b2`. The 2 failures are the known missing-data pair (`intervals_fix_b/final_make_test.log`, `baseline_make_test_02350b2.log`).

## Findings

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| F1 | Medium | `fragmentomics_tools/intervals.py:54-75` (`_strand_mask`) | M7 is incomplete. A plain DataFrame with no `strand` column under `same_strand=True` raises a raw `KeyError: 'strand'` from `overlap_indices` and `overlaps` in both argument positions, and from `nearest` on this branch alone. `merge` and `cluster` treat the same frame as strandless. The branch states two rules for one input. | `probe_shapes_e78.log`: `overlap_indices(rdf,plain) ss=True: RAISE KeyError: 'strand'` (also `overlaps`, `nearest`, plain/plain). `cluster(plain) ss=True` gives `[<NA>]`, and `merge(plain) ss=True` gives 0 rows. A `RegionDataFrame` always has `strand` (`dataframe.py:509-510`), so only plain frames reach this path. | After the merge with `version_2-intervals`, use its `_strand_values` (a missing column reads as all `"."`) in `_strand_mask` and in `_cluster_df`. Then one rule covers all five ops. Add `overlaps(rdf_plus, plain_no_strand, same_strand=True) == [False]` in both positions. |
| F2 | Medium | `fragmentomics_tools/intervals.py:208-215` | The empty path and the non-empty path give different `overlap_bases` values for the same row. Under `how="right"`/`"outer"`, an unmatched B row gets `overlap_bases = 0` when A is empty, but `<NA>` when A is non-empty. | `probe_shapes_e78.log`: `overlap_indices emptyA[slice] how=right` gives `[[<NA>, 0, 0]]`. `overlap_indices nomatch how=right` gives `[[<NA>, 0, <NA>]]`. `test_overlap_indices_empty_a` does not assert `overlap_bases` for the B rows. | Smallest change: fill B-only rows with `pd.NA` in `_unmatched_pairs` (separate fills for the A and B parts), so the empty path matches the non-empty path. Pin it with a test that compares the empty-A result to a no-overlap non-empty result. Whether unmatched-B should be `0` everywhere is a separate decision for the owner. |
| F3 | Medium | `intervals.py:589-591`, `:95`, `:526`, `:652`; `docs/architecture/interval_api_design.md:284-286` | The new docstrings, comments and doc text contain history narration and audit tags. The owner rule says: plain current-behaviour statements only. | `_cluster_df`: "(audit M3). An earlier version gave each one a cluster of its own, which ``merge`` turned into an output row." Design doc: "An earlier version gave each such row a cluster of its own ... so it was corrected (audit M3)." `_unmatched_pairs`: "(audit M6)". `cluster` and `merge` comments: "(M6)". | Delete those sentences and tags. Keep the current-behaviour statement and the bedtools-verified sentence. Test comments such as "(2.0.0 audit L3)" are pointers, not narration. Removing them too is optional. |
| F4 | Low | `fragmentomics_tools/intervals.py:526-532` | The guard `if b is not None and len(b) == 0: b = None` has no observable effect. Its comment says object-dtype columns "would leak into the concat". With the guard removed, `cluster(a, empty_from_bed)` gives the same labels and dtype for both `same_strand` values and `min_dist` in {0, None, 5}. | Mutant M6e survived the full targeted set. Direct probe with the guard deleted: labels `[0, 1]`, dtype `int64`/`Int64`, identical. | Delete the guard and the second half of the comment. Or add a test that fails without it, if a real failing input exists. (A guard against a mistake the code cannot make.) |
| F5 | Low | `docs/architecture/interval_api_design.md:304`; `API_DOCUMENTATION.md:342-343` | The signature tables still give `cluster(...) -> Series[int]`. Under `same_strand=True` it now returns nullable `Int64`, also for all-stranded input (it was `int64` at base). Only the docstring and the new design paragraph say so. Also, the edited line `interval_api_design.md:570` is not rewrapped (~130 characters). | `probe_shapes_base.log`: `cluster nonempty ss=True: Series dtype=int64`. `probe_shapes_e78.log`: `dtype=Int64`. No production caller uses `cluster(same_strand=True)` (grep outside `test/`). | Write `-> Series[int] (Int64 when same_strand=True)` in both tables. Rewrap line 570. |
| F6 | Low | `test/test_interval_inputs.py:184-217, 252-261` | The tests do not pin dtypes or full values. `test_merge_empty` passes at base for `same_strand=True` even when base returned object-dtype `start`/`stop`. The nearest and overlap empty tests assert no dtypes. Plain-DataFrame `test_nearest` checks only `distance`, and `test_cluster_two_frame` checks only `len`. | `probe_shapes_base.log`: `merge empty[bed] ss=True` gives dtypes `['object','object','object','object']`, and `red_base.log` shows `test_merge_empty[*-True]` passing at base. | Assert `dtypes` equal to the non-empty result's dtypes for each op. Assert `a_pos`/`b_pos` in plain-frame `nearest` and the label in plain-frame `cluster`. |
| F7 | Low | `fragmentomics_tools/intervals.py:321-325` (pre-existing path) | Dtypes differ between the empty and non-empty paths. Empty paths return `Int64` for all three columns. Non-empty `how="anti"` returns `b_pos` `object` and `overlap_bases` `int64`. On this branch alone, non-empty `nearest` returns `int64` `a_pos`/`b_pos`, and `float64` `b_pos` when no neighbour exists. | `probe_shapes_e78.log`: `overlap_indices nomatch how=anti dtypes=['Int64','object','int64']`, `nearest otherContig dtypes=['int64','float64','Int64']`. After the merge with `version_2-intervals`, `nearest` is `Int64` throughout (`probe_shapes_merged.log`). `anti` remains. | In the anti block, set `b_pos` with `pd.array([pd.NA]*n, dtype="Int64")` and cast `overlap_bases` to `Int64`. The `nearest` part needs no action after the merge. |

The L1 pointer target exists: `interval_api_design.md` §"The real-data baseline" has the deliberate-differences table (lines 597-600). M3 needs no row in it. Pre-migration `merge_regions(s=True)` ran `bedtools merge -s`, which drops `.` rows, so M3 restores parity with 1.x.

## Conflict map: `version_2-intervals` (743d705, 382ee9c, 88bcb77) x this branch

[Verified] There are **no textual conflicts**. I cloned to `mergeclone/` and ran `git merge --no-ff --no-commit origin/version_2-intervals` on `e78abd4` (git 2.48.1). Result: "Automatic merge went well". It auto-merged `intervals.py` and `test_bedtools_equivalence.py`, and added `test_interval_nearest_strand.py`. On the merged tree the targeted set (`test_interval_inputs`, `test_interval_nearest_strand`, `test_interval_corner_cases`, `TestSameStrandMergeCluster`, `TestClosestSynthetic`, `--bedtools`) gives **265 passed** (`merged_targeted.log`).

These are the hunks that touch the same region or the same semantics. Each needs a deliberate choice at merge time:

| # | location | A (`version_2-intervals`) | B (this branch) | merged result | resolution |
|---|---|---|---|---|---|
| C1 | `nearest` entry, `intervals.py` ~L411-416 | Moves the `direction` validation to the top, before `_assert_same_ref`. Removes `import bioframe`. | Adds the empty-input guard after `_assert_same_ref`. | Order: direction check, ref check, empty guard. Correct: an invalid `direction` raises even on empty input. | Accept git's merge. |
| C2 | `nearest` empty handling | `_closest_subset` already returns null rows for empty `b_rows` and an empty frame for empty `a_rows`, without calling bioframe. | `_unmatched_pairs` guard before `_positional`. | The two overlap. The guard runs first, so `_closest_subset`'s empty branches are reached only through strand/direction subsets. | Keep both. B's guard is the M6 contract at the entry point. A's branches are needed for empty subsets. Optional: write the guard with `_closest_subset`'s column builder so that one helper defines the null-row shape. |
| C3 | strand semantics for a frame without a `strand` column | `_strand_values`: missing column means all `"."`. | `_cluster_df`: missing column means label `-1` (strandless). `_strand_mask` still raises `KeyError`. | Three implementations of one rule. `nearest` becomes consistent (null rows). `overlap_indices`/`overlaps` still raise (F1). | After the merge, route `_strand_mask` and `_cluster_df` through `_strand_values`. This fixes F1 for all ops. |
| C4 | `nearest(same_strand=True)` when no B qualifies | One null row per A row (H1). | On this branch alone, the empty-B path gives a null row, but the non-empty path drops the A row (pre-H1 filter). | A's search replaces the filter. Empty and non-empty agree (null row). | Accept A's code. The inconsistency on B alone ends at the merge. |
| C5 | `nearest` output dtypes | `_closest_subset` returns `Int64` for all columns. | The empty path returns `Int64` for all columns. | Consistent (`probe_shapes_merged.log`). | No action. Closes the `nearest` half of F7. |
| C6 | `test/test_bedtools_equivalence.py` | Row-set assertions in `TestIntersectSynthetic` and `TestRealData*` (~L230-860). | L4 key checks in `TestClosestSynthetic` (~L632-640). New class `TestSameStrandMergeCluster` after it (~L644-703). | Disjoint hunks. Auto-merged. | Accept. A's `test_intersect_f_half_reciprocal` docstring points to `test_interval_nearest_strand.py`. That file exists after the merge. |
| C7 | tests of `.` under `same_strand` | `test_interval_nearest_strand.py`: `.` A row → null `nearest` row. | `test_interval_inputs.py`: `.` row → dropped by `merge`, null label in `cluster`. | No overlap. The two files state compatible rules (`.` matches nothing). | Accept. |

## Mutation results

The script is `mutate.py`, and the log is `mutation.log`. Each mutant was run against `test_interval_inputs.py`, `TestSameStrandMergeCluster` (`--bedtools`), `TestRefMismatchRaises` and `TestOverlapIndicesCornerCases`.

| mutant | plausible wrong implementation | result | killed by |
|---|---|---|---|
| M3a | treat `"."` as a third strand (the bioframe `on=['strand']` semantics) | KILLED | `test_merge_same_strand_drops_strandless_rows` |
| M3b | `merge` keeps the unlabelled rows (no drop) | KILLED | `test_merge_same_strand_drops_strandless_rows` |
| M3c | `cluster` returns `-1` instead of null | KILLED | `test_cluster_same_strand_nulls_strandless_rows` |
| M3d | no strand column → singleton clusters (old behaviour) | KILLED | `test_merge_same_strand_plain_without_strand_column` |
| M6a | `how="anti"` with empty B drops A rows | KILLED | `test_overlap_indices_empty_b[slice-anti]` |
| M6b | `how="right"` with empty A drops B rows | KILLED | `test_overlap_indices_empty_a[slice-right]` |
| M6c | `nearest` with empty B returns no rows | KILLED | `test_nearest_empty_b[slice]` |
| M6d | empty `merge` loses the ref | KILLED | `test_merge_empty[slice-False]` |
| M6e | remove the empty-B → `None` guard in `cluster` | SURVIVED | none. The guard has no effect (F4). |
| M7a | ref check without the `None` exemption | KILLED | `test_overlap_indices_either_side[hg38]` |
| M7b | ref check removed | KILLED | `test_ref_mismatch_still_raises_between_rdfs` |
| M7c | `_ref` from `hasattr(frame, "ref")` (a `ref` column counts) | KILLED | `test_plain_frame_with_ref_column_has_no_ref` |
| M7d | `merge` invents a ref for a plain frame | KILLED | `test_merge_plain_has_no_ref` |

12 of 13 mutants are killed. The survivor is a code defect (dead guard), not a test gap.

## Evidence files (this directory)

`probe_shapes.py` plus `probe_shapes_{base,e78,merged}.log`. `probe_m3.py` plus `m3_bedtools_{base,e78}.log` and `m3_{base,e78}.pkl`. `red_base.log`, `green_e78.log`, `merged_targeted.log`, `mutate.py` and `mutation.log`. `src_base/` and `src_e78/` are `git archive` trees. `mergeclone/` is the trial merge; it is not committed.
