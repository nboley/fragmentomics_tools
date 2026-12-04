# Phase 4a-ii implementation review, round 2 — `version_2-4a-ii` @ `fa5b450`

Reviewer: implementation-review agent, 2026-12-04. Scope: `git diff 3f7e28b fa5b450`
(`7035269`, `b3ece21`, `7707da5`, `a73cb81`, `fa5b450`), plus a re-check of round 1
(`4a_ii_review.md`). Scratch: `/efs/analytics/nathanboley/em_evidence/version_2/4a_ii_review_r2/rv/`.

**Grade: A-.** The premise is correct: the fix round closes F1-F9. No new Critical,
High or Medium finding. The new findings are two Low and three Info.

Where I worked: I read nothing from the busy worktree and ran nothing there.
- [Verified] `/efs/.../4a_ii_review_r2/tree_fa5b450` equals `git archive fa5b450` (`diff -rq` rc 0).
- [Verified] I ran every test and mutant on private `git archive` copies under `rv/`:
  - `a_fa5b450`: the commit under review.
  - `b_3f7e28b`: the commit before the fix round.
  - `b_prod`: the `fa5b450` tests on top of the `3f7e28b` production files, for the red check.
  - `mut`: the mutant copy. It was restored after each mutant and is byte-equal to `a_fa5b450` at the end.
- [Verified] The fixture is unchanged. `git diff --stat 3f7e28b fa5b450 -- test/fixtures/` is empty.
  The manifest has 912 lines: a header plus 911 rows, of which 8 are `refused`.

---

## 1. Findings (new in round 2)

| ID | Sev | File:Line | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| N1 | Low | `test/fragment_array/test_weight_callbacks.py:397-417` | [Verified] The new `-O` subprocess test (F4) passes no `cwd` and no `PYTHONPATH`. The child process imports `fragmentomics_tools` from its cwd. If cwd is not the repo root, the child imports the editable install, which is the **main checkout** `/home/nathanboley/src/fragmentomics_tools`. The test then tests the wrong tree. It is correct under `make test`, because `make test` runs from the repo root. | Run from `rv/` against `a_fa5b450/test/...`: the F4 test **FAILED** (it imported the main checkout's `assert`). The F2 subprocess test in the same run passed, because it uses `cwd=REPO` (`f4_cwd_probe.log`). The editable location comes from `pip show`. | Pass `cwd=<repo root>` to `subprocess.run`, as `test_positional_annotation.py` does. Or set `env["PYTHONPATH"]`, as the restored F1 test does. |
| N2 | Low | `fragmentomics_tools/geometry.py:65-69`; `annotation.py:34-47` | [Verified] The F3 fast path adds an unstated limit to the discovery contract. If an annotation type **subclasses a scalar type** (`str`, `int`, `bytes`, `float`, `datetime`, `Decimal`, …), the fast path skips its column. Discovery then misses the column, so the annotation is left stale. The protocol guard (`TypeError` for `on_resize` without `can_widen`) is also bypassed for such types. No type in the repo does this: `RegionFragmentArray` and the test doubles are plain classes. | `probe_fastpath.py`: 23 column shapes give the same result with and without the fast path, except 3. The 3 that differ are `str`-subclass annotation, `int`-subclass annotation and `str`-subclass with `on_resize` only (`probe_fastpath.log`). `None`, `NaN`, `NaT`, `pd.NA`, and str/int/float/bool/bytes/datetime/Decimal/Interval mixed with an RFA all give `mixed` or `mixed-integer`, so the full scan still runs on them. | Add one sentence to the `PositionalAnnotation` docstring and to step 1 of the reconciliation draft: annotation types must not subclass a scalar type. A code change is not needed. |
| N3 | Info | `test/test_region_dataframe_ops.py` (`TestDiscoveryReadsEveryValue`) | [Verified] No test pins that `"mixed-integer"` and `"mixed"` stay out of `_SCALAR_KINDS`. Mutant X4 adds `"mixed-integer"`: it **survives** all 555 unit tests. With X4, a column of `[0, rfa, rfa, …]` (an int placeholder for "no array") is skipped and left stale. X3 (`"mixed"` added) is killed by 38 tests. X5 (`skipna=False`) is an equivalent mutant: it changes cost only. | `mutants_r2.log`. Production code at `fa5b450` is correct: `int_then_rfa` gives `mixed-integer` and the full scan runs (`probe_fastpath.log`). | Add `[0] + arrays[1:]` beside the `None`-in-row-0 case. |
| N4 | Info | `fragmentomics_tools/annotation.py:79-83` | [Inferred] `__reduce__` returns a 2-tuple, so pickling drops the instance `__dict__`. On Python 3.10 (the pinned env) nothing is lost. On 3.11+, notes added with `add_note()` would not survive a process boundary. | Python is `3.10.19` (`probe_fastpath.log`). Pool and `ProcessPoolExecutor` both deliver the typed error (`pool_ppe_r2.log`). | Optional: `return (type(self), (self.column, self.method, self.detail), self.__dict__)`. |
| N5 | Info | `version_2:docs/pending/release_2_0_0/design_reconciliation_4a_ii/`, `version_2:CHANGELOG.md:38-39` | [Verified] The draft lags `fa5b450`. OPEN.md item 5 says F4 is still present at `b3ece21`, but `a73cb81` fixed it. CHANGES row 10 and the "PHASE 4 CUT INTO THREE" row list only `7035269` and `b3ece21`. The CHANGELOG bullet "Bad input raises `ValueError`" does not cite `a73cb81`. `_SCALAR_KINDS` includes `"categorical"`, which can never be reached because of the `dtype != object` guard. This is harmless. | Read from `git show version_2:…` and `geometry.py:63`. | Docs phase: add `7707da5`, `a73cb81` and `fa5b450`, and retire OPEN item 5. |

No undeclared behaviour change was found in the fix round:
- [Verified] F4 changes `set_fragment_array_weights` without arrays from `AssertionError` to `ValueError`.
  The commit title declares this. `_check_has_fragment_array` has one caller (`dataframe.py:1598`).
  No test or script catches the old `AssertionError`.
- [Verified] F3 changes no result except N2's scalar-subclass case.

## 2. Each fix — correctness, red/green, expected values

| Fix | Correct & complete | Would the test fail without the fix? | Expected values |
|---|---|---|---|
| F1 `7035269` | [Verified] The class is byte-identical to `734b267` (1559 chars compared). | n/a, it is a restoration. It passed once in `4a_ii_fix/f1_run.log` (35.8 s). | Unchanged from the original. |
| F2 `b3ece21` | [Verified] Round-1 probes re-run on `fa5b450`: plain `Pool` gives "raised in parent: AnnotationCannotFollowError". Before the fix it HUNG. `ProcessPoolExecutor` gives the typed error. Before the fix it gave `BrokenProcessPool`. | [Verified] Both new tests FAIL on `b_prod` (`red_3f7e28b.log`). Mutant F2a (default `__reduce__`) is killed by both. F2b (detail dropped) is killed by the round-trip test. | The type, message and three fields are compared with the original object. The worker test asserts `"TYPED ann expand_regions"`. |
| F3 `7707da5` | [Verified] Performance is restored. Best-of-N in ms, two rounds, on archives (`bench_r2.log`; other pytest jobs ran at the same time, so medians are noisy): see the table below. [Verified] Semantics: see N2 and N3. | Pins existing behaviour: `TestDiscoveryReadsEveryValue` passes on `b_prod`, which is expected because it tests the scan. It kills R3b, R7 and X3. | Built from the fixture by construction: row 0 is set to `None`, and one `_Track` is placed in a `_WideTrack` column. |
| F4 `a73cb81` | [Verified] It is a `raise ValueError`, and the message names `attach_fragment_arrays(`. | [Verified] It FAILS on `b_prod`. Mutant F4a (`assert False`) is killed. See N1 for the cwd caveat. | String checks on the child's stdout. |
| F5 `fa5b450` | [Verified] | Pins existing behaviour (production was already correct). Round-1 mutant R1 and my non-crashing variant R1c (first row with that label) are both killed, **only** by `test_duplicated_input_index_uses_parent_position`. | `start+2` and `stop-3` come from first principles. The arrays come from `binned[j].subset_by_region(out row j)` by position. It shares `subset_by_region` with production, as round 1 noted. |
| F6 `fa5b450` | [Verified] | Pins existing behaviour. R11 (expand bypasses layer 2) is killed, among others, by `test_oriented_arrays_are_refused[expand_regions]`. Round 1 showed that M5a and M5b (summit and motif bypass) are killed elsewhere. | Matches the refusal text, and `_assert_untouched` checks that the frame is unchanged. |
| F8, F9 | [Verified] The `isinstance` check replaces the vacuous string check. The dead parameter is removed. | n/a | n/a |
| Contig-end test | [Inferred] The arithmetic in the comment holds: row 5 ends 10 bp before the end of chr1, and a shrink of 2 keeps it inside the 60 bp buffer. | Pins existing behaviour. The commit says so. | The surviving index `[7,3,11,0,5]` is stated literally. |

F3 performance, best-of-N in ms (`bench_r2.log`):

| Case | `734b267` (pre-4a-ii) | `3f7e28b` | `fa5b450` |
|---|---|---|---|
| plain 100k `resize_regions` | 65.7 / 57.9 | 85.7 / 68.0 | 57.4 / 53.4 |
| plain 100k `truncate` | 25.3 / 27.4 | 50.2 / 39.8 | 28.2 / 30.9 |
| +2 string columns, `resize` | 68.6 / 81.6 | 172.1 / 154.7 | 81.6 / 79.3 |
| +2 string columns, `truncate` | 56.9 / 64.9 | 131.2 / 139.9 | 55.7 / 54.5 |
| SRDF 1000, `resize` | 827 / 712 | 564 / 711 | 575 / 620 |

The plain-frame overhead in round 1 was +43-75%. It is now within noise of pre-4a-ii. SRDF times did not change.

### Mutation table (round 2; unit set of 555 tests plus `test_weight_callbacks.py`; `mutants_r2.py`, `mutants_r2.log`)

| Mutant | Result | Killer(s) |
|---|---|---|
| R1 parent found by the new frame's index label (survived round 1) | **KILLED** | `test_duplicated_input_index_uses_parent_position` |
| R1c parent = first row with that label | **KILLED** | same test, only |
| R3b `all`→`any` (survived round 1) | **KILLED** | `test_mixed_widenable_and_narrow_types_refuse` |
| R7 discovery reads the first value only (survived round 1) | **KILLED** | 3 tests in `TestDiscoveryReadsEveryValue` |
| X3 fast path skips `"mixed"` | KILLED (38) | |
| X4 fast path skips `"mixed-integer"` | **SURVIVED** | N3 |
| X5 `skipna=False` | SURVIVED | Equivalent mutant: it changes cost only |
| F2a no `__reduce__` | KILLED (2) | |
| F2b `__reduce__` drops `detail` | KILLED (1) | |
| F4a back to `assert` | KILLED (1) | |
| R11 `expand_regions` bypasses layer 2 | KILLED (≥10) | includes F6 `[expand_regions]` |

## 3. Round-1 re-check

| R1 id | Status | Evidence |
|---|---|---|
| F1 (High) | **Closed** | The restoration is verbatim (§2). |
| F2 (Med) | **Closed** | Pool and PPE probes deliver the typed error. The tests are red before the fix. F2a and F2b are killed. |
| F3 (Med) | **Closed** | The plain-frame cost is back to the `734b267` level (§2 table). The only semantic exception is N2. |
| F4 (Med) | **Closed** | `raise ValueError` names the correct method. The `-O` test is red before the fix (test caveat N1). |
| F5 (Low) | **Closed** | R1 and R1c are killed, built positionally. |
| F6 (Low) | **Closed** | All 3 missing entry points are pinned. |
| F7 (Low) | **Closed** | R3b and R7 are killed. |
| F8 (Low) | **Closed** | `test_region_dataframe_ops.py:1002`. |
| F9 (Low) | **Closed** | `test_sdf_findings.py:191`. |
| F10 (a)(b) | **Closed by the draft** (not yet applied) | CHANGES rows 4-5. Step 4: "A value that is `None`, or a plain scalar … passes through unchanged". The section after the steps covers any subclass and any column name. |
| F10 (c) | **Closed (by decision)** | CHANGES: "verified, requiring no change". It is cosmetic, and the doc does not discuss empty-output dtype. |
| F11 (Info) | **Closed (no action needed)** | Neither the draft nor `CLAUDE.md` cites the manifest as evidence for ref, strand or containment (`grep manifest reconciliation.diff`: no hits). |
| D1 | **Closed by the draft** | Steps 2-3: parent found "by the carried position". |
| D2 | **Closed by the draft** | Step 1, "Discover, first". It also describes the `infer_dtype` fast path. Add N2's limit. |
| D3 | **Closed by the draft** | Step 3 says refusal is up front for containment only. Step 4 covers `ValueError` inside the hook. |
| D4 | **Closed by the draft** | Same as F10(a)(b). |
| D5 | **Partly closed** | The design doc is closed by CHANGES rows 6-12. **Open:** `CLAUDE.md:193` (identical at `fa5b450` and `version_2`) still says the refactor "deletes the override code that is currently the only reference". That has been past tense since `d8aa783`. Line 181's "through every SRDF geometry override" is historical and acceptable. The draft does not touch `CLAUDE.md`. |

## 4. Design divergences

| ID | Design / draft says | Code does | Recommendation |
|---|---|---|---|
| DD1 | Draft step 1: "a column whose values are all one scalar kind … is skipped" | It also skips columns whose values are instances of **scalar subclasses**, including annotation types that subclass a scalar (N2). | Add the limit to the protocol docstring and to step 1. |
| DD2 | Draft OPEN.md item 5: F4 open at `b3ece21` | Fixed in `a73cb81`. | Retire the item. Cite the fix commits (N5). |

No Critical design divergence: the implementation matches the approved contract, and the
draft describes the code as built.

## 5. Grade: **A-**

- [Verified] All of F1-F9 are closed. Every fix that changes production code has a test that is red before the fix.
  Every test that only pins existing behaviour is declared as such. The three mutants that survived round 1 are now killed, each
  by the new test intended for it.
- [Verified] The fixture is unchanged. The fast path is semantically equal to the full scan on every realistic
  column shape I probed, and it removes the plain-frame cost.
- Against A: N1 is a cwd-dependent test that gives a false red outside `make test`, and N2 is an
  undocumented contract limit. Both are one-line fixes. Neither blocks the merge.
- Not checked by me: the full `make test` / `make test-realdata` totals (the EM reads
  `4a_ii_fix/final_*.log`) and the manifest check (run separately by the EM).
