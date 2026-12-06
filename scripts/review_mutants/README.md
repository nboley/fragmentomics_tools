# Consolidated mutant-harness runner — fragmentomics_tools 2.0.0

One command runs every review mutant harness built during the `version_2` /
2.0.0 release (dataframe-layering refactor + ref-check phase) against any
tree, so the "simplification pass must not un-kill a mutant" gate has a
single pass/fail command instead of six scattered scripts.

## The one command

```
/home/nathanboley/miniconda3/envs/biomarker_env/bin/python run_all.py <TREE> \
    --tsv <OUT.tsv> [--workers N] [--scratch-root DIR] \
    [--harness NAME ...] [--mutant ID ...]
```

`<TREE>` must be a plain directory — a `git archive <commit> | tar -x -C <dir>`
export — **not** a git working tree or worktree (the script refuses a tree
that has a `.git`). It is never edited: `run_all.py` copies it once per
worker into `--scratch-root` (default: `<tsv's dir>/_scratch`), applies one
mutant at a time to the worker's copy, runs that mutant's harness's own test
selection with the pinned interpreter
(`/home/nathanboley/miniconda3/envs/biomarker_env/bin/python`) under a
timeout, restores the file from the pristine in-memory copy, and moves on.
So a run looks like:

```
git archive <commit> | tar -x -C /tmp/does-not-matter-where/tree
/home/nathanboley/miniconda3/envs/biomarker_env/bin/python run_all.py \
    <that dir>/tree --tsv results.tsv --workers 4
```

`results_b3ece21.tsv` beside this file is the validation run, on an export of
`b3ece21`.

## Why path handling needed a fix, not a mutant change

Every original harness assumed a different, now-stale way of locating the
tree, and none of them survive being pointed at a disposable scratch copy
unchanged:

- `4a_ii/mutants.py` and `4a_ii_review/mutants_review.py` hard-code
  `W = "/home/nathanboley/src/fragmentomics_tools/.claude/worktrees/v2-4a-ii"`.
  That worktree no longer exists.
- `4a_ii_fix/mutants_fix.py` reads `W = os.environ["MUT_TREE"]` — already
  parameterised, but still a single path, not a reusable CLI contract.
- `ref_phase_review/mutants.py`, `ref_phase_review_r2/mutants_r2.py` and
  `ref_fix/mutants_fix.py` use relative paths and `git checkout --` with no
  `-C`, i.e. they assume `cwd` IS the one true checkout.
- **The deeper trap, found while building this runner:** `fragmentomics_tools`
  is pip-installed **editable**, pointing at the live repo
  (`/home/nathanboley/src/fragmentomics_tools`). Running `python -m pytest`
  from *any other directory* risks importing the editable-installed package
  instead of the scratch copy under test — a wrong-tree run that would look
  identical to a right-tree run except for silently wrong mutant verdicts.
  Measured directly: `cd <scratch>; python -m pytest` **does** resolve
  `fragmentomics_tools.__file__` to the scratch copy (`python -m` inserts
  `cwd` at `sys.path[0]`, ahead of the editable `.pth`), but this script does
  not rely on that alone — it also sets `PYTHONPATH=<scratch>` (the same
  belt-and-suspenders the review's own `bench.py`/`verify_manifest.py` used:
  *"Usage: PYTHONPATH=<tree> python bench.py"*, and it verifies the
  resolution once per worker by printing `fragmentomics_tools.__file__`
  (logged as `import path OK for <tree>: ...` at the start of every run).

**The fix applied uniformly to all six harnesses: `<TREE>` is a required CLI
argument; `run_all.py` sets both `cwd` and `PYTHONPATH` to the worker's
scratch copy for every harness, and verifies the import path once per
worker.** The mutant `(file, old_text, new_text)` triples themselves are
copied byte-for-byte from the harness that defined them — nothing about what
any mutant *does* was changed.

Also: `run_all.py` calls `python -m pytest <args>` directly under its own
`subprocess.run(..., timeout=...)` rather than shelling out to `make test`.
This reproduces `make test`'s own behaviour (`Makefile:253-271`: pin the
interpreter, prepend its `bin/` to `PATH`, run
`pytest $PYTEST_ARGS`) without depending on the Makefile surviving the
simplification pass unchanged, and it gives every mutant an enforced,
per-mutant timeout instead of inheriting `make test`'s single 3600s/900s
budget. A timeout is reported as `status=error`, `note=HUNG: killed after Ns`
— per this repo's convention, a hang is a finding, not a flake.

## Mutant inventory

27 + 31 overlap heavily (`4a_ii_review` and `4a_ii_fix` share the same
20 `R*` + 7 `IMPL_*` mutants; `ref_phase_review` and `ref_fix` share the same
18 `M*` mutants). They are listed once per harness below because each
harness pins a *different target tree* and therefore a different expected
verdict — see "Expected outcome" for why re-running the same edit against a
later tree can legitimately flip SURVIVED → KILLED (a later round fixed the
test gap) or KILLED → target-missing (a later commit reworded the code).

| Harness | Source | Mutants (n) | Target tree (when authored) | Test selection |
|---|---|---|---|---|
| `4a_ii` | `4a_ii/mutants.py` | 7: M1, M2, M3, M4, M5a, M5b, M5c | `d8aa783`/`8737d19` | direct `pytest`, 2 files `-k` filtered |
| `4a_ii_review` | `4a_ii_review/mutants_review.py` | 27: R1,R1b,R2,R3,R3b,R4,R5,R5b,R5c,R6,R6b,R7,R8,R9,R10-R13,R14,R15 + IMPL_(M1,M2,M3,M4,M5a,M5b,M5c) | `8737d19` | `make test` PYTEST_ARGS, 6 unit files |
| `4a_ii_fix` | `4a_ii_fix/mutants_fix.py` | 31: same 20 R + 7 IMPL + X1,X2,X3,X4 | `b3ece21` (HEAD; only F1+F2 committed) | same 6 files + `test_weight_callbacks.py` |
| `ref_phase_review` | `ref_phase_review/mutants.py` | 18: M1-M18 | `1cb184f` | `make test` PYTEST_ARGS, handle-reuse + region-ops + 2 module doctests |
| `ref_phase_review_r2` | `ref_phase_review_r2/mutants_r2.py` | 17: M3,M9,M17,M11_pre615_formula,F1,F2,F4,F11,N1-N9 | `d6deaea` | adds `test_bg_e2e.py`, `test_orientation_real_data.py`, `dataframe.py` doctest |
| `ref_fix` | `ref_fix/mutants_fix.py` | 22: M1-M18 + F1,F2,F4,F11 | `734b267` (only 7 of 22 actually re-run: M3,M9,M17,F1,F2,F4,F11) | handle-reuse + region-ops + `test_bg_e2e.py` + 2 module doctests |

**122 mutant applications total** (7+27+31+18+17+22).

## Expected outcome per mutant, at the tree the review that set it used

Status legend: K = killed, S = survived (a recorded finding, not a defect,
unless noted), EQ = survived and declared *equivalent* (no fix needed), T=
not run (not part of that round's actual harness execution — see notes).

### `4a_ii` (all at `d8aa783`/`8737d19`, implementer's own self-check)
All 7 KILLED. Source: `4a_ii_progress.md`, `mutants_ab.log`, `mutants_d.log`.

### `4a_ii_review` (at `8737d19`, round-1 review of phase 4a-ii — `4a_ii_review.md`)
| Mutant | Unit set | Frozen-ref set | Review finding |
|---|---|---|---|
| IMPL_M1 | K | — | |
| IMPL_M2 | K | — | |
| IMPL_M3 | K | S | F11: manifest is strand-blind |
| IMPL_M4 | K | — | |
| IMPL_M5a | K | — | |
| IMPL_M5b | K | — | |
| IMPL_M5c | K | — | |
| R1 | **S** | S | F5: no duplicate-input-index fixture |
| R1b | K | — | |
| R2 | K | — | |
| R3 | K | — | |
| R3b | **S** | S | F7: no mixed-annotation-type column |
| R4 | K | — | |
| R5 | K | — | |
| R5b | **S (EQ)** | — | author's own note: equivalent mutant, superseded by R5c |
| R5c | K | — | |
| R6 | K | K | |
| R6b | K | — | |
| R7 | **S** | — | F7: no partly-`None` column |
| R8 | K | S | F11: manifest is hg38-only |
| R9 | K | — | |
| R10-R13 | K,K,K,K | — | |
| R14 | K | K | |
| R15 | K | — | |

23/27 killed on the unit set; the 4 survivors (R1, R3b, R7, R5b) are each a
named review finding or a declared equivalent mutant, not a live defect.

### `4a_ii_fix` (fix agent's extension of the review harness)
**Never run to completion against a committed tree.** `4a_ii_fix_progress.md`
shows the fix session committed only F1 (`7035269`) and F2 (`b3ece21`) before
stopping; `mutants_c.log` (R3b re-tested, KILLED) and `f7_run.log` ran against
`4a_ii_fix/dev`, a `git archive 3f7e28b` **scratch copy with uncommitted
drafts of F3 and F7's fixes** — not the git branch. So at the real HEAD
`b3ece21`:
- R1-R15, IMPL_* carry the **same expected verdicts as `4a_ii_review`**
  above (the branch hasn't touched that code since), **except R3b**, whose
  fix was only ever drafted in `dev/` — at `b3ece21` it should still **SURVIVE**
  (F7 open), not match `mutants_c.log`'s KILLED.
- X1 (`_SCALAR_KINDS` fast-path for mixed columns) and X2 (fast-path skips
  all object columns): F3's perf fast-path was drafted in `dev/` only.
  Expect **target-missing** at `b3ece21` (no `_SCALAR_KINDS` anywhere in
  `geometry.py` at that commit).
- X4 (`_check_has_fragment_array` assert → raise): F4's fix was drafted in
  `dev/` only. Expect **target-missing** at `b3ece21` (the code there is
  still the original bare `assert`).
- X3 (`AnnotationCannotFollowError.__reduce__`): F2 **was** committed
  (`b3ece21` IS F2's commit). Expect **KILLED**.

### `ref_phase_review` (at `1cb184f`, round-1 review of the Ref phase — `ref_phase_review.md`)
15/18 killed. Survivors: M3 (F6: no plain-`ref`-column test), M9 (F7: only
one live handle ever tested), M17 (F8: no contig-absent-from-h5 fixture). All
other mutants (M1,M2,M4-M8,M10-M16,M18) KILLED.

### `ref_phase_review_r2` (at `d6deaea`, round-2 review — `ref_phase_review_r2.md`)
16/17 killed. The lone survivor, N3 (`__and__` drops its explicit
`_raise_if_mixed_refs` call), is declared **equivalent**: `pandas.concat`
always puts `self` first, so `__finalize__` runs the same check anyway.
M3, M9, M17 (re-pointed at the new `_raise_if_mixed_refs` helper) and M11
(re-expressed as `M11_pre615_formula`, the pre-`615adc3` formula) are now all
KILLED — round 2 is exactly the fix for round 1's three survivors plus F1.

### `ref_fix` (ends at `734b267`; only 7 of 22 catalogued mutants actually re-run)
`ref_fix_progress.md` + `mutants_summary.log`: **M3, M9, M17, F1, F2, F4, F11
all KILLED** (these are the three round-1 survivors plus the four new
fixes). M1,M2,M4-M8,M10,M12-M16,M18 were never re-run at this commit — they
were trusted to still kill because the fix commits didn't touch that code.
This runner, run against `b3ece21`, is the first time all 22 are actually
executed.

## Results at `b3ece21`

See `results_b3ece21.tsv`. `b3ece21` (branch `version_2-4a-ii`) is downstream
of **every** fix above: round-1 and round-2 of the Ref phase (`a85f268` ..
`d6deaea`), and phase 4a-ii through its F1 (`7035269`) and F2 (`b3ece21`)
fixes — but *not* 4a-ii's F3/F4/F7 (never committed; see `4a_ii_fix` above).

<!-- RESULTS_TABLE -->

## Where a result differs from the harness's own original log, and why

<!-- DIFFERENCES -->

## Result summary at `b3ece21` (EM, 2026-12-04)

123 mutants, 5,075 s. 100 killed, 11 survived, 12 target-missing.

- Expected survivors: R1, R3b, R7 (their tests landed after `b3ece21`), R5b
  (equivalent), N3 (equivalent).
- Expected target-missing: X1, X2, X4 (code landed after `b3ece21`); the
  round-1 Ref-phase M1, M2, M3, M11 (code reworded; round 2 re-points them).
- **Unexpected survivor: M13 `iter_region_row_drops_ref`** (both Ref harnesses).
  No test calls `iter_region_row`, then or now. It was killed at `1cb184f`
  only through the four SRDF geometry overrides, which called it; 4a-ii
  deleted them. It now has no caller in the library.

M13 (`iter_region_row_drops_ref`) is retired: `iter_region_row` was removed in
2.0.0, so the mutant has no target.
