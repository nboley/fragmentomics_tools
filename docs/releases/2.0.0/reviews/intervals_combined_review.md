# Combined review: `version_2-intervals` (`02350b2..10b3c3b`), fragmentomics_tools 2.0.0

Reviewer: implementation-review agent, 2026-12-04. The worktree was read only.
Every run used the `git archive 10b3c3b` export in `src/` (and `base/` = `02350b2`)
in this directory, with `biomarker_env` python and its `bin/` on PATH (bedtools 2.31.1).

## Grade: **B+** for the module as shipped. The branch's own work is A-.

The premise is partly wrong. The branch closes every finding of both earlier
reviews (two are partly open, both trivial). The merge is clean. The strand
rule is now unified for four of five read paths. But `intervals.py` as a whole
does not meet the bar. `overlap_indices` gives wrong rows for
`how ∈ {left, outer, anti}` when it uses `same_strand=True` or a `min_frac`
filter. It raises for `how ∈ {right, outer}` in the same case (F1, High). The
bug was already present at `02350b2`. No review saw it, because no test or
differential combines a filter with a non-inner join. `intervals.py` is new in
2.0.0, so the release ships this bug. A 14-line fix is sketched and verified
below. With F1 fixed, the module grade is A-. With F1 and F2 fixed, it is A.

If the EM scopes F1 out of this merge as pre-existing, the grade for the
branch's own diff is **A-**. No Critical or High finding is in that diff.

## Evidence

- [Verified] Live bedtools differential, `probe_diff.py` → `probe_diff_300.log`.
  It uses 300 seeded random frame pairs with 0-11 rows each. Strand mix: `+`, `-`, `.`, `None`
  and BED3 (no strand column, passed as a plain DataFrame). Input kinds rotate:
  RDF, plain frame, RDF with `None` strands. Empty A and empty B occur
  (n=0 draws). Results at `10b3c3b`:
  - **0 mismatches** for `closest` with `-d`, `-s`, `-D a -id`, `-D a -iu`,
    `-D a -id/-iu -s`, `-k 2`, `-k 3 -s`, `-k 2 -D a -iu`, `-io`, `-io -s`,
    `-D a -id -io`. It also has 0 for `merge -s -d 0/5`, `cluster -s -d 0/5`,
    `intersect -wa -wb`, `-wa -wb -s`, `-v` and `-loj`, and for `overlaps(same_strand=True)`
    vs `-u -s`. `closest` rows that differ are all ties. Each one equals bedtools
    `-t all` output cut to k rows by (distance, B position). That is the
    documented tie rule (28 of 300 frames for `-d`).
  - **Mismatches**: `intersect -v -s` 26/300, `-loj -s` 26/300, `-v -f 0.5`
    24/300, `-loj -f 0.5` 24/300 (F1).
- [Verified] bedtools 2.31.1 treats BED3 as strandless under `-s`: `closest -s`
  gives `. -1 -1`, and `merge -s`, `cluster -s` and `intersect -s` give no rows. Under `-D a`,
  BED3 A is oriented as `+` (`bt/`, commands in the session). This matches
  `_strand_values` (missing column = all `.`).
- [Verified] Result dtypes are `Int64` for all `overlap_indices` (all `how`, both
  `same_strand`) and `nearest` paths. This covers non-empty, no-match, empty-A slice,
  empty-A `from_bed`, empty B and plain A. `cluster` is `int64` / `Int64`
  under `same_strand`, as documented. `merge` columns and dtypes are the same for
  non-empty, empty and all-dropped input (`probe_shapes.py` → `probe_shapes.log`).
  One exception: F1's raise.
- [Verified] Targeted suite at `10b3c3b`: `test_interval_inputs`,
  `test_interval_nearest_strand`, `test_interval_corner_cases` and
  `test_bedtools_equivalence` with `--bedtools` give **332 passed**
  (`head_targeted.log`). Agent figures (make test 1846, test-equivalence 59,
  test-realdata 62) were not re-run, as instructed.
- [Verified] Merge `68b72d5`: `git show --cc` has no combined hunk in
  `intervals.py`. The only combined hunk is a disjoint insertion in
  `test_bedtools_equivalence.py`.
- [Verified] Narration and audit-ID grep over every added line of
  `02350b2..10b3c3b`: no "earlier/previous/used to/no longer/fixed" text and no
  `audit`, `AUDIT` or `pending/` pointer. The ID-shaped hits are fixture labels
  (`B0`, `B1`) and CHANGELOG entry labels (`CHANGELOG B19`, `B5`, `B6`) (F8).
- [Verified] F1 fix sketch (`fixsketch_F1.diff`, applied to a copy). The
  differential has 0 mismatches in all 8 intersect variants (`probe_diff_fixsketch.log`).
  The targeted suite plus `test_dataframe` gives **354 passed** (`fixsketch_targeted.log`).
  Both repros give the bedtools answer (`repro_postfilter.py`, `repro_right_ss.py`).

## Findings

| ID | Severity | File:Line | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| F1 | **High** (pre-existing at `02350b2`; ships in 2.0.0) | `fragmentomics_tools/intervals.py:247-338` | `overlap_indices` applies the strand and fraction filters to rows of an already-joined result. (a) `left`/`outer`: a failed pair becomes a null row. An A row with one valid match then gets an extra null row, and an A row with two failed pairs gets two null rows. (b) `anti`: an A row is returned although it has a valid same-strand or fraction match, because one of its *other* pairs failed. This contradicts the docstring ("A rows with **no** match in B") and `bedtools intersect -v -s`. (c) `right`: a B row whose pairs all failed is dropped, not returned with null `a_pos`. (d) `right`/`outer` raise `ValueError: cannot convert NA to integer` when any B row is unmatched, because `has_overlap` tests only `b_pos`. It is also the third answer for "unmatched row", next to the empty path and the plain no-overlap path that B's F2 aligned. | `repro_postfilter.log`: A `[100,200)+`, B0 `[150,160)+`, B1 `[170,180)-`: `how="anti", same_strand=True` gives `a_pos [0]`. bedtools `-v -s` gives nothing. `left` gives `[(0,0),(0,NA)]`. `repro_right_ss.log`: `right`/`outer` raise. The same at `base/`. Differential: 26/300 (`-v -s`), 24/300 (`-v -f 0.5`). No in-repo caller passes `same_strand` or `min_frac` (grep of `fragmentomics_tools/`, `scripts/` and `background_model/`), so no current output is affected. | Always join `how="inner"`, drop failed pairs, then add the unmatched rows from what survives with `_unmatched_pairs(setdiff(A), setdiff(B))`. `anti` keeps only the A part. This also routes the empty and non-empty paths through one null-row builder. Sketch: `fixsketch_F1.diff` (+14/−25), 354 passed, 0 differential mismatches. Add `-v -s`, `-loj -s`, `-v -f`, `-loj -f` to `TestClosestStrandDifferentials`'s intersect sibling, with a fixture where one A row overlaps a same-strand and an opposite-strand B. Add a `right`/`outer` + filter corner test. |
| F2 | Medium | `intervals.py:54-63`, `:482-486` | The unified rule is not total. `_strand_values` passes values through, so `pd.NA` (object column or `StringDtype`) reaches `== "+"` and raises `TypeError: boolean value of NA is ambiguous` in all five ops under `same_strand`. `nearest(direction=)` with a `StringDtype` NA raises `IndexError` inside bioframe. The docstring says "a missing value match[es] nothing". `direction` also does not read `_strand_values`: bioframe reads `a["strand"]` itself (`strands1 != "-"`). So the module has two strand readers. They agree on `+`, `-`, `.`, `None`, `NaN` and categorical (`probe_na.log`), and differ on `pd.NA`. | `probe_na.log`: `None`, `NaN` and categorical are correct in every op. `pd.NA` raises in every op. | In `_strand_values`: `s = df["strand"]; return s.where(s.isin(["+", "-"]), ".").to_numpy(dtype=object)`. In `nearest`, when `direction` is set, use `a = a.assign(strand=_strand_values(a))` and always pass `direction_col="strand"`. That deletes the `if "strand" in a.columns` branch and makes `_strand_values` the only strand reader. Add one `pd.NA` case per op. |
| F3 | Low | `test/test_interval_corner_cases.py:1433-1451`; strand tests | Test gap. Mutant S7 (orient by strand only when **B** has a strand column) survives all 332 targeted tests. The second case of `test_direction_with_strandless` claims "without a strand column", but `_rdf` always adds `strand="."` (`dataframe.py:509-510`). So the no-column path is never exercised there. No test runs a `-` A against a B frame without a strand column under `direction`. | `mutation_results.log` S7: 332 passed. The differential probe covers that case and matches bedtools, so the code is correct today [Inferred: BED6 A x BED3 plain B frames occur in about 16% of 300 draws]. | Pass a plain `pd.DataFrame` for the no-column case. Add `nearest(rdf_minus_A, plain_B_no_strand, direction="upstream")` and expect the higher-coordinate B. |
| F4 | Low | `intervals.py:442-444`, `:534-545` | The merge left two builders of the `nearest` null-row frame. `_closest_subset`'s two empty branches rebuild `_unmatched_pairs(a_rows, [], "distance", pd.NA)` by hand. After that change, `nearest`'s entry guard is reached only for a case that `_closest_subset` already handles. (B review C2, optional then.) | Code read. | `if len(a_rows) == 0 or len(b_rows) == 0: return _unmatched_pairs(a_rows, [], "distance", pd.NA)` in `_closest_subset`. Keep or drop the entry guard: it still saves `_positional` on empty input, so keeping it is fine. |
| F5 | Low | `intervals.py:434-444` | `k` is not validated. Every other bad argument (`how`, `pad`, `reciprocal`, `min_dist`, `direction`) raises before the empty-input guard, with our wording. `k=0` or `k=-1` raises bioframe's `k>=1 required` on non-empty input, and on empty input it returns null rows. This is the same backend-wording leak that `_check_min_dist` exists to prevent. | `probe_na.log` (`k 0 nonempty RAISE ValueError k>=1 required`, `k 0 emptyB` gives a null row). | `if k < 1: raise ValueError(f"k must be >= 1, got {k}")` beside the `direction` check. |
| F6 | Low (pre-existing) | `intervals.py:129-144` | `_deterministic_order` still narrates history: "The Phase 0 design made it part of the contract", "This predates the position-space refactor: the original implementation shows the same instability." The 2.0.0 rule is no narration. | `grep -n "Phase 0\|predates"`. Not in the branch diff. | Keep the rule and the measured reason (order follows hash randomisation). Delete the two history sentences. |
| F7 | Low | `test/test_bedtools_equivalence.py:~668`, `:~730`; `test/test_interval_nearest_strand.py:20` | Test helpers are duplicated across the merge: `TestSameStrandMergeCluster._bed6` (B) and `_write_bed6` (A) write the same BED6 in one file. `_triples` is defined in two test files. | Code read. | Use `_write_bed6` in `TestSameStrandMergeCluster`. Import `_triples` from one place, or accept it as test-local. |
| F8 | Info | `intervals.py:45`; `test/test_interval_inputs.py:14`; corner-case recipe tests | `CHANGELOG B19` / `B5` / `B6` are CHANGELOG entry labels, not audit or review IDs. They point at a committed, versioned file, so they do not go stale like a `docs/pending/` pointer. | `CHANGELOG.md:230`. | None required. |

No code references a removed feature (`pybedtools`, the old overlap family,
`inplace`, SRDF geometry overrides) [Verified: full read of the diff].

## Coherence of `intervals.py` as one piece

| Property | State |
|---|---|
| One strand rule | [Verified] `_strand_values` is the only reader for `overlap_indices`, `overlaps`, `nearest(same_strand)`, `cluster` and `merge`. `+`/`-` are the only strands, and `.`, `None`, `NaN` and a missing column match nothing. `direction` reads the column through bioframe, which agrees on every value except `pd.NA` (F2). The predicate "is `+` or `-`" is written three times (`_strand_mask`, the `nearest` groups, the `_cluster_df` loop). That is acceptable; a `_STRANDS = ("+", "-")` constant would make it one. |
| One empty-input rule | [Verified] Every op validates its arguments, then the ref, then returns an empty or null-row result with normal dtypes. One exception: `k` (F5). The **non-empty filtered** path of `overlap_indices` breaks the unmatched-row rule (F1). |
| Consistent dtypes | [Verified] `Int64` throughout for pair results. `cluster` is `int64`, or `Int64` under `same_strand` (documented). `merge` is the same for empty and non-empty input. |
| Duplicated helpers from the merge | One in production (F4) and two in tests (F7). `_strand_values` was defined twice before `10b3c3b`. `10b3c3b` moved it and removed the copy. |

## Re-check: Fix A review (`intervals_fix_a_review/REVIEW.md`)

| ID | State | Evidence |
|---|---|---|
| F1 design doc silent on `direction`/`same_strand` | Closed | `interval_api_design.md` +397-415 states both rules and "DECIDED (owner, 2026-12-04)". `bedtools_equivalence.md` adds `-s`, `-D a`, `-k` and `-io` sections. |
| F2 differentials outside `test-equivalence` | Closed | `TestClosestStrandDifferentials` is in `test_bedtools_equivalence.py:780`. `test_interval_nearest_strand.py` has no `_BEDTOOLS` copy. |
| F3 history narration in `nearest` | Closed | `intervals.py:459-462` states only the rule. |
| F4 hand-rolled direction swap | Closed | `direction_col="strand"` (`:482-486`). Residual: a second strand reader (F2). |
| F5 ties unstated | Closed | Docstring `:398-402`, both docs, `test_tie_returns_lowest_b_position`. The probe shows every tie row follows the stated rule. |
| F6 `test_direction_with_strandless` weak | Partly | Exact `(b_pos, distance)` assertions and a correct comment. Its "no strand column" case still has one (F3). |
| F7 set compare hides duplicates | Closed | `assert len(ours_list) == len(ours)`. |
| F8 audit pointer in test header | Closed | The header states the contract only. |
| F9 no real-data `closest` | Closed | `TestRealDataClosest` (`-d -s`, `-D a -id`). |
| F10 merge interaction | Confirmed | Clean merge; `_closest_subset` empty branches still needed (F4 refines). |

## Re-check: Fix B review (`intervals_fix_b_review/REVIEW.md`)

| ID | State | Evidence |
|---|---|---|
| F1 `KeyError: 'strand'` on a plain frame | Closed by `10b3c3b` | `TestSameStrandNoStrandColumn`. Mutants S1 and S2 are killed (9 tests each). The BED3 differential matches. |
| F2 empty vs non-empty `overlap_bases` for B rows | Closed | `_unmatched_pairs` fills B rows with `pd.NA`, pinned by `test_overlap_indices_empty_a_matches_no_overlap`. The filtered path is still a third shape (F1). |
| F3 narration and audit tags | Closed | The grep is empty. |
| F4 dead empty-B guard in `cluster` | Closed | Removed in `03e7867`. |
| F5 signature tables, rewrap | Partly | Both tables say `Int64 when same_strand=True`. Design-doc line ~589 is still unwrapped. The file has many long lines, so no action is needed. |
| F6 dtypes and values not pinned | Closed | `test_overlap_indices_dtypes_match_non_empty`, `test_nearest_empty_dtypes`, `test_merge_empty` (dtypes from a non-empty result), and exact values in plain-frame `nearest`/`cluster`. |
| F7 anti dtypes | Closed | `Int64` in `probe_shapes.log`. |

## Mutation results (unified strand rule)

Harness: `mutate.py`. One textual edit per mutant on a copy of `src/`. Tests:
the 4 targeted files with `--bedtools` (332 tests). Log: `mutation_results.log`.

| Mutant | Wrong implementation | Result | Killed by |
|---|---|---|---|
| S1 | Missing strand column reads as all `+` | KILLED | 9 (`TestSameStrandNoStrandColumn`, plain-frame `merge`) |
| S2 | Missing strand column raises `KeyError` (pre-`10b3c3b` `_strand_mask`) | KILLED | 9 |
| S3 | `None`/`NaN` strand read as `+` | KILLED | 2 (`test_cluster_same_strand_none_strand_is_strandless`, `test_cluster_two_frame`) |
| S4 | Overlap `same_strand` as an equality join (`.` matches `.`) | KILLED | 5 (incl. `test_overlap_dot_vs_dot_same_strand`) |
| S5 | `nearest(same_strand)`: `.` A rows search `.` B rows | KILLED | 6 (incl. 4 bedtools differentials) |
| S6 | `cluster`/`merge(same_strand)`: `.` rows cluster together | KILLED | 10 |
| S7 | `direction` oriented by strand only when B also has a strand column | **SURVIVED** | 0: a test gap (F3), not a code defect |

6 of 7 are killed. S3 is killed by only 2 tests, both on `cluster`. No overlap
or `nearest` test uses a `None` strand. The differential probe covers that case
and matches.

## Files in this directory

`probe_diff.py` + `probe_diff_300.log` (head) / `probe_diff_fixsketch.log`;
`probe_shapes.py` + `probe_shapes.log`; `probe_na.py` + `probe_na.log`;
`repro_postfilter.py`/`.log`, `repro_right_ss.py`/`.log` (base and head);
`mutate.py` + `mut_S*.log` + `mutation_results.log`; `head_targeted.log`;
`fixsketch_F1.diff` + `fixsketch_targeted.log`; `bt/` bedtools probes;
`src/` = `10b3c3b` export, `base/` = `02350b2` export, `fixsketch/` = F1 sketch copy.
