# Review: `version_2-intervals` (`02350b2..88bcb77`), audit fixes H1, H2, M4

Reviewer: implementation-review agent, 2026-12-04. Read-only on the worktree.
All runs used `git archive` copies under this directory (`head/` = 88bcb77,
`base/` = 02350b2, `merged/` = merge-tree with `version_2-intervals-b`,
`mut/` = mutants).

## Grade: **A-** (meets the merge bar)

The two production fixes are correct against a live `bedtools` 2.31.1. Every new
test fails on `02350b2` where it should. A test kills 9 of 10 mutants. The 10th
mutant is equivalent code, not a wrong implementation. No Critical or High
finding. The two Medium findings are about where the specification is written
down, not about computed results.

## Premise

The premise is correct. `nearest(same_strand=True)` now matches
`bedtools closest -s`, and `nearest(direction=...)` now matches
`bedtools closest -D a`. One stated assumption needs a note: the task treats H2
as decided. AUDIT.md H2 asked for an owner ruling. The code implements
`-D a`, but no design document records that ruling (F1).

## Evidence

- [Verified] Live bedtools semantics, `bt/` probes in this directory (output
  quoted in the session; re-run with the commands in `bt/*.bed`):
  - `-s`: an A row with `.` gives `. -1 -1` (unmatched). A `.` B never matches.
  - `-D a -id` on `+`/`-`/`.` A rows (A 500-600, B0 100-200, B1 800-900):
    `+` -> B0 `-301`, `-` -> B1 `-201`, `.` -> B0 `-301`. So `.` is treated as `+`.
  - `-D a -iu`: `+` -> B1, `-` -> B0, `.` -> B1.
  - An overlapping B (550-650) is reported with distance 0 under both `-id` and
    `-iu`, for all three A strands. `-io` removes it.
  - Ties: default `-t all` prints both tied B rows. `-t first` prints the lower one.
  - `-k 2 -s` with one same-strand B prints one row (with a warning).
  - An A row with no B on its contig prints `. -1 -1`.
- [Verified] `head/`: `test_interval_nearest_strand.py` + `test_interval_corner_cases.py`
  with `--bedtools`: **189 passed** (`head_targeted.log`).
- [Verified] Red check: the new test file run against `02350b2` code:
  **19 failed / 8 passed** (`red_at_02350b2.log`). All 6 H1 tests and the 4
  minus-strand / mixed H2 tests fail. The 8 that pass on base are the `+`/`.`
  direction tests, the overlap test, the `-k 2` and `-io` differentials (no
  strand or direction involved), and the two fraction differentials. That is the
  expected split.
- [Verified] Hand computation of every expected tuple in
  `TestNearestSameStrand` and `TestNearestDirection` (gap + 1 from the stated
  coordinates). All agree. `test_intersect_fraction_nonzero` counts (2 and 1)
  also agree by hand. The differentials take their expected set from a live
  bedtools run. No expected value was copied from our code's output.
- [Verified] `make test-realdata`-style run of
  `test_regenerated_manifest_matches_the_committed_one` with `--realdata` on
  `head/`: **1 passed** (`realdata_manifest.log`). The default-path `nearest`
  digest (`ctcf_x_blacklist`, 964,593 rows) is unchanged.
- [Verified] Agent evidence: `make test-equivalence` at 88bcb77 = **42 passed**;
  baseline `make test` at 02350b2 = 2 failed / 1713 passed / 3 skipped (the two
  known missing-data failures). `make_test_final_88bcb77.log` is empty: that run
  was still in progress at review time. Expected total is 1718 + 27 = 1745.
- [Verified] Extra probes on `head/` (`probe_review.py`, `probe_review.log`):
  duplicate and non-default index labels map back to positions correctly under
  `same_strand` and `direction`; a frame without a `strand` column acts as all
  `.`; a `None` strand acts as `.`; empty A and empty B give empty / null rows;
  result dtypes are `Int64`.

## Findings

| ID | Severity | File:Line | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| F1 | Medium (Design Divergence: design silent) | `docs/architecture/interval_api_design.md` (~291, 463); `docs/architecture/bedtools_equivalence.md` (§`closest -d`, ~145-173) | The new semantics exist only in the docstring. The design doc does not define `direction`, and AUDIT H2 asked for an owner ruling on it. `bedtools_equivalence.md` calls itself the specification for the equivalence suite but has no `-s`, `-D a`, `-k`, `-io` entries. | [Verified] `grep -n direction\|same_strand` on both docs: `direction` appears only in the signature and the bioframe mapping table. | Add to interval_api_design: `same_strand` restricts the search (bedtools `-s`), `.` matches nothing; `direction` is relative to A's strand (bedtools `-D a`), `.` acts as `+`, overlaps count on both sides. Record the owner ruling for H2. Add matching rows to bedtools_equivalence.md. |
| F2 | Medium | `test/test_interval_nearest_strand.py:162-288` | The new bedtools differentials are outside `test_bedtools_equivalence.py`, so `make test-equivalence` (the target that turns a missing bedtools into a failure) does not run them. Under `make test` they skip when bedtools is absent. AUDIT H1 asked for the `-s` differential "in the equivalence suite". The file also re-implements `_BEDTOOLS` / `_require_bedtools`. | [Verified] Makefile:309-311 collects only `test/test_bedtools_equivalence.py`. The module comment at :164-168 states the choice. | Move `TestBedtoolsDifferentials` and its helpers into `test_bedtools_equivalence.py` and reuse its `BEDTOOLS` and `_require_bedtools`. Or add the file to the `test-equivalence` target. |
| F3 | Low | `fragmentomics_tools/intervals.py:399-403` | A history narration was added: "(the earlier implementation) dropped the A row ...". The task rule forbids this. | [Verified] diff `02350b2..88bcb77`. | Replace with the rule only: "Strand restricts the search, not the answer: bedtools `closest -s` returns the nearest same-strand B even when an opposite-strand B is nearer. So each A strand is searched against only the B rows it may match." |
| F4 | Low | `fragmentomics_tools/intervals.py:418-438` | The hand-rolled direction swap duplicates `bioframe.closest(direction_col=...)`. bioframe 0.8.0 uses `along = strands1 != "-"`, which is exactly our `.`-as-`+` rule. The comment's reason ("its `.` handling is not part of our contract") is weak: the new differential now pins that handling. | [Verified] `bioframe/ops.py:993-1013`. Mutant M9 (use `direction_col="strand"`, no swap) passes all 196 targeted tests. | Optional. Use `direction_col="strand"` when the column exists and delete the `minus` split. The differential catches a future bioframe change. Or keep the code and correct the comment. |
| F5 | Low (pre-existing) | `fragmentomics_tools/intervals.py:340-377` (docstring) | Tie behaviour is not stated. With `k=1`, ours returns one B: the lowest B row *position*. bedtools default `-t all` returns every tied B; `-t first` returns the lowest *coordinate*. The differential fixture is tie-free by construction, so no test compares ties. Not introduced by this branch. | [Verified] `probe_review.log` "tie" lines; `bt/` tie probe. With B rows in reverse coordinate order, ours returns position 0 (1200-1220); bedtools `-t first` returns 880-900. | Add one docstring sentence: one B per rank, ties broken by lowest B row position, unlike bedtools `-t all`. Optionally pin it with a corner test. |
| F6 | Low | `test/test_interval_corner_cases.py:1428-1454` | `test_direction_with_strandless` still asserts only `up != down`, and its comment ("bioframe treats strandless as +") is now stale: our code decides, not bioframe. AUDIT H2's second fix item was not applied in place. | [Verified] the diff does not touch this file. `test_unstranded_is_treated_as_plus` in the new file covers the behaviour. | Assert `b_pos == 0` up and `b_pos == 1` down, and fix the comment. Or delete the test as a duplicate. |
| F7 | Low | `test/test_interval_nearest_strand.py:256` | The differential compares sets, so a duplicate row in our output is invisible. | [Inferred] `set(_triples(...))`. The corner tests compare lists, so they partly cover this. | Add `assert len(ours_list) == len(set(ours_list))`. |
| F8 | Low | `test/test_interval_nearest_strand.py:1-8`, section headers | The module docstring and section headers point to audit IDs and `docs/pending/.../AUDIT.md`. Pending docs move, so the pointer goes stale (the same class as AUDIT L1). | [Verified] file header. | State the contract (bedtools `-s`, `-D a`) without the audit pointer. |
| F9 | Low | `test/test_bedtools_equivalence.py` | AUDIT M4 named "real-data `closest`" among the missing differentials. None was added. | [Verified] no `closest` in `TestRealData*`. | Optional: add `closest -d -s` and `closest -D a -id` on the CTCF x blacklist pair, compared as row sets. |
| F10 | Info | — | Interaction with `version_2-intervals-b`: the merge is textually clean, and the targeted suite passes on the merged tree. Branch b adds a whole-frame empty-input return in `nearest` before `_positional`. This branch's `_closest_subset` empty branches stay necessary, because a strand subset can be empty when the frame is not. `_strand_values` reads only columns, so branch b's plain-DataFrame inputs work. Branch b's `merge`/`cluster -s` drop `.` rows, which agrees with this branch's `.`-matches-nothing rule. | [Verified] `git merge-tree --write-tree 88bcb77 version_2-intervals-b` -> `9ffcb48`, no conflicts (`merge_tree.txt`). `merged/`: 263 passed (`merged_targeted.log`; includes `test_interval_inputs.py`). | None. Merge in either order. |

No Critical or High findings. No code references a removed feature: the diff adds
no use of `pybedtools`, the old overlap family, `inplace`, or SRDF overrides
[Verified: diff read in full].

## Mutation results

Harness: `mutate.py`. Each mutant is one textual edit to `intervals.py` at 88bcb77.
Tests: `test_interval_nearest_strand.py`, `test_interval_corner_cases.py`,
`test_bedtools_equivalence.py::TestClosestSynthetic`, with `--bedtools`.
Full output: `mutation_results.log`.

| Mutant | Wrong implementation | Result | Killing tests (count) |
|---|---|---|---|
| M1 | Strand-blind search, then drop mismatched rows (the `02350b2` design) | KILLED | 12 |
| M2 | `.` matches `.` under `same_strand` (equality join) | KILLED | 5 |
| M3 | A `.` B matches any stranded A | KILLED | 5 |
| M4 | A `.` A is oriented as `-` for `direction` | KILLED | 6 |
| M5 | `direction` is genomic, strand ignored (the `02350b2` behaviour) | KILLED | 10 |
| M6 | `direction` inverted on every strand | KILLED | 15 |
| M7 | `.` A rows dropped instead of returned as null rows | KILLED | 6 |
| M8 | `b_pos` not mapped from subset position back to frame position | KILLED | 10 |
| M9 | bioframe `direction_col="strand"`, no swap | SURVIVED: equivalent | 0 (see F4) |
| M10 | `direction` also drops overlapping B | KILLED | 4 |

Each of M1-M8 and M10 is killed by at least one hand-computed test in
`TestNearestSameStrand`/`TestNearestDirection` and by at least one bedtools
differential, so neither oracle is the sole guard.

## Docstrings

[Verified] `nearest`'s docstring states the strand rules plainly: `same_strand`
searches only same-strand B, `.` matches nothing, an unmatched row is null;
`direction` is relative to A's strand, `.` acts as `+`, B's strand plays no part,
overlaps lie on neither side. Each claim matches the live bedtools output above.
The only history narration is the code comment in F3. Ties are not stated (F5).

## Not done, and why

- No test files were written and no fixes were applied. The worktree had a
  running `make test`, and the parent forbade runs inside it. All fixes above
  are small and belong to the branch owner.
- `make_test_final_88bcb77.log` was empty at review time. The full-suite result
  at 88bcb77 is not verified here.
