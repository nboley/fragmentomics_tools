# Review: M1 / M2 / M5 test fixes (`dba53f4`, `8d5daa9`, `f8e1709`)

**Grade: B+.** The test behaviour is correct and verified. The grade is below A- for one reason: two of the three commits add history narration. The owner prohibits that, and the M1 docstring contains the exact example the task names. The fixes are text-only (F1-F3). Apply them and the grade becomes A. I did not edit the worktree, because the EM is running tests there.

## Evidence base

All runs used `/home/nathanboley/miniconda3/envs/biomarker_env/bin/python -m pytest -p no:cacheprovider`, with that env's `bin/` on PATH. Nothing ran in the worktree.

| Export dir | Source | sha |
|---|---|---|
| `new/` | `git archive f8e1709` | f8e1709 |
| `old/` | `git archive main` (pre-2.0; `dba53f4` is not an ancestor of `main`) | d54fb59a35f105c40581087852d739320007ff37 |
| `prefix/` | `git archive f8e1709^` (M5 pre-fix) | b5ee9b769beee1da72eccfbb4e3ef6cebac403a5 |

Logs: `run_new_m1_m2.log`, `run_old_m1_m2.log`, `old_per_assertion.log`, `m5_matrix.log`, `m5_messages.log`. Probe generators: `make_m5_probes.py`, `run_m5_matrix.sh`, `old_per_assertion.py`.

## Checks

**Expected values are derived by hand.** [Verified, by hand below]
- M1: rows `100-200` and `150-300` overlap, so they merge to `100-300`. B11 gives the columns `contig,start,stop,strand` and `strand="."`. The rows carry `+` and `-`, so the test also pins strand-blind merge (B3).
- M2, two frames: R0 `1000-1500` overlaps B0 `1300-2100`. R1 `2000-2100` overlaps B0 (`max 2000 < min 2100`). R2 `5000-6000` overlaps B2 and B3, and B17 keeps it once. R3 `9000-9100` overlaps nothing. Result: R0, R1, R2.
- M2, three frames: C0 `1000-1600` keeps R0. R1 vs C0 gives `max 2000 < min 1600`, which is false, so R1 drops. C1 `5100-5900` keeps R2. Result: R0, R2. R1 also rules out "overlap ANY later frame" semantics, because R1 overlaps B0.

**Each new assertion fails on pre-2.0 `main`.** [Verified: `run_old_m1_m2.log`, `old_per_assertion.log`]
- I extracted both test functions verbatim from `new/` with `ast` and ran them against `old/`. Both FAIL.
- M1 on `main`: len 2, cols `[contig,start,stop,name,score,strand]`, stop0 200, strand `['+','-']`. Four of the five assertions fail independently. Only `start == 100` holds.
- M2 on `main`, two frames: len 4, 8 columns (`*_other`), R2 duplicated. Three frames: `ValueError: Duplicate names are not allowed`.
- Both tests PASS on `f8e1709`. [Verified: `run_new_m1_m2.log`, 2 passed]
- The commit-message figures for `main` (2 rows / 6 cols; 4 rows / 8 cols) match my independent runs.

**M5 makes missing data a failure under `--bedtools` and keeps the skip without the flag.** [Verified: `m5_matrix.log`, `m5_messages.log`]
The probes are copies of the module, with `CTCF_BED` pointed into an empty directory, or with `BEDTOOLS = None`. The real EFS data was not touched. Scope: `-k RealData`, 11 tests.

| Tree | Probe | Flag | Result |
|---|---|---|---|
| pre-fix | data missing | none | 11 skipped |
| pre-fix | data missing | `--bedtools` | **11 skipped** (the defect) |
| pre-fix | bedtools absent, data present | none | **11 errors**: `None: not found` from `_sort_bed` (the second half of the audit's M5) |
| fixed | data missing | none | 11 skipped |
| fixed | data missing | `--bedtools` | 11 errors: `Failed: --bedtools was requested but real-data inputs are missing` |
| fixed | bedtools absent, data present | none | 11 skipped (`bedtools binary not found`) |
| fixed | bedtools absent, data present | `--bedtools` | 11 errors: `Failed: --bedtools was requested but bedtools binary was not found` |

- The fix closes both halves of the audit's M5. `real_bed_files` depends on `real_data`, so it is covered transitively. [Verified: `test/test_bedtools_equivalence.py:164-186` at f8e1709]
- The pattern matches the sibling modules. `test_orientation_real_data.py:255-257` and `:430-432` already call `_require_real_data(request)` inside class-scoped fixtures. [Verified]
- I did not re-run the 42-pass real-data claim, which takes 640 s. CLAUDE.md:30 records 42 passed at `b7ed13b`. [Unverified for f8e1709; `make test-equivalence` would verify it]

## Findings

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| F1 | Medium | `test/test_interval_corner_cases.py:472-475` (`test_single_bed` docstring) | The docstring narrates history: "it no longer delegates to from_bed, which would keep both rows along with their name/score/strand columns". The owner prohibits this, and the task names it as the example. | [Verified] `git show dba53f4` | Replace the docstring with: `"""A single path merges (CHANGELOG B11): overlapping rows collapse to one row with columns contig/start/stop/strand and strand "."."""` |
| F2 | Medium | `test/test_dataframe.py` (inline comment above `two_frame = ...`) | The comment narrates history: "The old join (B17) would instead give 4 rows (one per A/B overlap pair) with B's columns suffixed." | [Verified] `git show 8d5daa9` | Delete that sentence. Keep: "Two-frame subset: R3 is dropped (no overlap); R2 appears ONCE even though it overlaps two B rows." |
| F3 | Low | `test/test_dataframe.py:23-30` (module docstring) | The commit extends a history paragraph: "then removed for 2.0.0 (CHANGELOG B17): `intersect_region_dataframes` no longer joins at all. It now returns ...". The surrounding triage block was history before this commit, so this is local cleanup. It is not a regression. | [Verified] `new/test/test_dataframe.py:23-30` | Replace lines 23-30 with: "`intersect_region_dataframes` returns the rows of the first frame that overlap every later frame, once each, with the first frame's columns only (CHANGELOG B17). test_intersect_region_dataframe pins this." Owner call: also trim the 2026-09-24 triage narrative above it. |
| F4 | Low | `test/test_dataframe.py` (`test_intersect_region_dataframe` docstring) | The docstring states the half-open overlap rule. No fixture row is book-ended, so the test does not pin that rule. A closed-interval implementation passes. The intervals layer pins this boundary (AUDIT.md "Tests confirmed correct": pad/min_dist tables incl. G=0), so the gap is local. | [Verified by hand] No A stop (1500, 2100, 6000, 9100) equals a B/C start (1300, 4000, 5000, 5400, 1000, 5100). No B/C stop (2100, 4100, 5500, 6000, 1600, 5900) equals an A start (1000, 2000, 5000, 9000). So no pair is book-ended. | Optional. Add A row `chr1:2100-2200`, which abuts B0's stop 2100, and expect it dropped. Or delete the half-open sentence. |
| F5 | Info | `test/test_bedtools_equivalence.py:165-173` | Under `--bedtools`, missing data now shows as setup **ERROR**, not FAILED. The exit code is 1 either way, so `make test-equivalence` cannot pass silently. The docstring and the commit say "failure". That is accurate in effect. | [Verified] `m5_matrix.log` ("11 errors", rc=1) | No change needed. |

Not raised: the per-test `_require_real_data(request)` calls in the TestRealData* bodies are now redundant. `test_orientation_real_data.py` uses the same belt-and-braces style, so removing them would be a style change, not a fix.

## Grade rationale

- M5: A. It closes both failure modes, verified across a 7-cell matrix. Its docstring states the constraint and does not narrate.
- M1 and M2: the substance is A. The values are derived by hand, every new assertion fails on `main`, and the chaining stage rules out union semantics.
- Overall B+, held down by F1 and F2: owner-directive violations in 2 of 3 commits. They need text edits only. With F1-F3 applied: **A**.
