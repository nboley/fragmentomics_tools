# Handoff — the `dataframe.py` refactor

Current as of **2026-11-12**. Branch `version_2`. **Do not trust a HEAD written
here** — query `git log`; a sha in this spot has already gone stale twice.

> **Why this file carries process detail now.** Everything in the "Phase 4
> decisions" section below previously lived only in `COORDINATION.version_2.md`,
> which is gitignored and dies with the worktree. The refactor then sat idle for
> 34 days and `main` moved 149 commits ahead, which is exactly the window in
> which that state would have been lost. The parent design
> (`dataframe_layering_design.md`) is reserved to the owner and has not been
> edited since `308f84d`, so the durable home for these facts is here.

## Goal

Break `RegionDataFrame` into four layers — data model, interval algebra,
annotation, analysis — so that interval and geometry code can be imported
without pulling in pysam, the motif stack and `pybedtools`, and so that adding
a data source stops meaning adding a method to the class.

Progress on the headline metric: **61 methods → 41**. `import
fragmentomics_tools.dataframe` went **2,779 → 1,633** modules.

## Reference documents

| File | Role |
|---|---|
| [`dataframe_layering_design.md`](dataframe_layering_design.md) | **The parent design.** Layers, annotation protocol, Phases 3-4. Carries inline reconciliation notes marking what is done and what was superseded. |
| [`dataframe_critical_review.md`](dataframe_critical_review.md) | Findings ledger. Its `## Open` section is the live list of remaining defects — currently just the `parallel_apply` fork exposure. |
| [`interval_api_design.md`](../architecture/interval_api_design.md) | The interval API, **implemented**. Holds the nine binding Requirements. |
| [`bedtools_equivalence.md`](../architecture/bedtools_equivalence.md) | `bedtools` → `intervals` mapping, every row verified against the live CLI. |
| `CLAUDE.md` (worktree root) | Binding convention, not design. **Read first.** |
| `COORDINATION.version_2.md` | Per-worktree process state. Gitignored, dies with the worktree, so nothing durable may live only there. |

## Where to work

```
worktree   /home/nathanboley/src/fragmentomics_tools/.claude/worktrees/f10-test-fix
branch     version_2    (HEAD 308f84d == origin/version_2, 0 behind main)
python     /home/nathanboley/miniconda3/envs/biomarker_env/bin/python
```

The directory is still named `f10-test-fix`; the branch was renamed and the
directory was not. The **repo root** is a different checkout on
`background-model-v2` holding another session's uncommitted work — never write
there. Other live worktrees: `background-model-work`, `cut-site-model`,
`fragmentomics-tools-improvements`, `recovery-threshold`.

## Baselines — measure your own, do not quote these

Measured at `b7ed13b` (2026-11-12). **`make test` now collects `tests/` too**
(`PYTEST_ARGS` is `test/ tests/ fragmentomics_tools/`), so any figure below
~1000 in this repo's history predates that and is not comparable.

```
make test                            2 failed / 1307 passed / 3 skipped / 3 xfailed   (total 1315)
make test-realdata                   70 passed
make test-equivalence                42 passed
import fragmentomics_tools.dataframe 1679 modules (total)
```

The 2 failures are a known missing-data pair (`test_slice_encode_big_wig`
needs an ENCODE bigwig; `test_get_one_hot_encoded_sequence` needs the
in-package GRCh38 reference), so **`make test` exits nonzero at baseline**.
Exit 137 means it HUNG — diagnose with `py-spy dump --pid`, never re-run as a
flake.

## What is done

| Phase | Goal | Outcome |
|---|---|---|
| Interval API, Phases 0-2 | Replace 13 `bedtools`-backed methods with five free functions on `bioframe`; drop `pybedtools` | Done and archived. `intervals.py` has `overlap_indices`, `overlaps`, `nearest`, `cluster`, `merge`. `merge` is byte-identical to `bedtools` on 964,593 real regions. |
| Orientation defect fix | Fix two silent-corruption defects in `from_fragments_h5` | Construction-time autoflip **removed entirely** — the block hand-duplicated `reverse_strand()` and had drifted, losing the strand reversal and never reversing `weights` at all. Merged to `main`, **released as v1.5.0**. |
| D3 — required-column deletion | Remove `_required_columns`, which meant three different things and was unenforced | Done. `groupby().first()`, `describe()` and `.T` now work. `save_as_bed` on an SRDF stopped emitting the h5 path (6 columns → 4, owner-approved). |
| D4 — docs archive | Separate implemented designs from pending ones | `docs/architecture/` created; the two complete interval docs moved there. |
| Layering Phase 3 | Move geometry/resizing/binning and `FlDist` out of `dataframe.py` | Done. New `geometry.py` and `fldist.py`, neither importing `dataframe.py` (verified by blocking the import, not by reading it). Import weight held at 1,633. |

## What is left

1. **Layering Phase 4 — annotation protocol. IN PROGRESS.**
   Specified in the layering design under "Annotation: composition, not a value
   protocol" and "`SampleAndRegionDataFrame` — the hardest problem". **That
   document's Phasing section is STALE** — see the cut below, which was never
   written into it. `lift_over` is out of scope entirely.

## Phase 4 decisions — DURABLE RECORD (read before touching Phase 4)

**The phase was cut into three (owner, 2026-10-08).** It was one phase and too
large.

| Piece | Content | State |
|---|---|---|
| **4b** | Annotation-source helpers: `attach_columns`, `attach_prefixed`, the `get_pfm` stack-reduce, shared orientation implementations | **DEFERRED.** Needed by nothing in 4a. Candidate to ride with the `joblib` consolidation, which is the same "collapse duplicated plumbing" shape |
| **4a-i** | Define `PositionalAnnotation`; `RegionFragmentArray` satisfies it. **The four SRDF overrides stay in place and stay the code that runs** | **DONE** |
| **4a-ii** | Flip layer 2 to discovery + up-front refusal + hook; delete the four overrides | **GATE SHUT** — needs the `shrink_only` decision below |

**Why 4a splits there, and it is not about diff size.** 4a-i is the only window
in which a *differential* test can exist: while the overrides still run they are
the reference implementation, and 4a-ii deletes them. The precedent is measured
— reverting Phase 3's entire 448-line extraction while keeping all tests left
**all 612 pre-existing tests passing**, because the suite exercises the method
API that both trees satisfy identically. **Suite parity is not evidence that a
refactor of this shape preserves behaviour.**

**The reference is now frozen as DATA, not code** (`ad8d6f3`).
`test/fixtures/srdf_differential_manifest.tsv` holds 911 rows — 8 transforms ×
4 datasets (`plain`, `weighted`, `reindexed`, `oriented`), digesting **every**
`RegionFragmentArray.__init__` field with the list derived from the signature,
including 8 refusal rows. The relabelled `hg19` dataset was retired on
2026-12-04 by an owner-approved, diff-verified removal of exactly 8 rows. Both the override path
and the hook path are asserted against it, so 4a-ii has something to check
itself against after the overrides are gone. The live-vs-live differential
cannot survive 4a-ii: its opening `assert any(stale)` requires the layer-2 free
function *not* to resize the arrays, which 4a-ii makes false by construction.
**Verified to discriminate at 1e-6** — a relative weight perturbation of
`1.000001` fails the hook assertion while the override still matches.
`orientation_manifest.tsv` was inadequate as a fallback: it covered 3 of the 8
transforms and its `rfa_digest` hashed no weights, gc or methyl.

### OPEN: `shrink_only` cannot express the refusals — this gates 4a-ii

The design has layer 2 read one `shrink_only: ClassVar[bool]` and raise "if the
transform can widen". The annotation's boolean says only *"I cannot widen"*; it
cannot say whether a **given call** widens. There are **four** refusal shapes,
not the three the design implies:

> **Superseded in part (2026-12-02).** `bin_regions_into_windows` no longer
> takes `mode=`; `"exact"`, `"valid"` and `"full"` are deleted, and the SRDF
> override's mode-based refusal went with them. Every window now lies inside
> its parent, so the `bin_regions_into_windows` row below and the
> `mode="exact"` overhang defect no longer exist. The old `"valid"` trim is
> replaced by `resize_regions(stride * (region_lengths // stride))`, which
> centres strand-aware (owner ruling D14). The rest of this section stands.

| Method | Refuses when |
|---|---|
| `expand_regions` | unconditionally, when arrays are attached |
| `resize_regions(new_size)` | `(self.region_lengths < new_size).any()` — **data-dependent** |
| `bin_regions_into_windows(mode=)` | `mode not in ("exact","valid")` |
| `truncate_regions` / `_resize_region_boundaries` | **never — no refusal exists**, they rely on callers |

Define widening as *"does any output row request coordinates outside its input
row's span?"* rather than *"is the new length greater?"*. `mode="full"` rounds
the region **up** so it grows; `"valid"` shrinks the region so the window
overhang is absorbed; `"exact"` returns the region unchanged.

**The span predicate is STRICTLY BETTER than the current mode checks, not
merely equivalent — and that is a live defect, found 2026-11-20.** With
`mode="exact"` and `stride < window_size`, the windows overhang the parent
region: `bin_regions_into_windows` adds `window_size - stride` to every window
stop (`geometry.py:383`) and `exact` leaves no headroom to absorb it. Measured
on a parent `chr1:1000-2000` with `window_size=200, stride=100`: the last
window is **1900-2100**, overhanging by **100 bp**; `valid` with the same
parameters overhangs by 0. The SRDF override **allows** `exact`, so an
annotated frame then asks `subset_by_region` for a region past the array's end
and hits its bare `assert` — an `AssertionError`, or a silently short array
under `python -O`. The frozen reference does not catch it because
`bin_256_exact` uses `stride == window_size`.

So the mode check is wrong in **both** directions: it admits this unsafe call,
and it refuses safe ones (`"full"` does not grow when the length is already a
multiple of `stride`). The span predicate gets both right. All three remain
computable on the OLD frame, which is what the design's rule 2 requires.

**Recommended (not yet ruled on):** keep `shrink_only` a plain `ClassVar[bool]`,
and have layer 2 compute one `widens` flag per operation feeding a single shared
check. Those predicates are *geometry* facts, which layer 2 may know; what it
must not know is what a fragment array is.

### Call sites: the design's list of four is INCOMPLETE

- **`truncate_regions` is a FIFTH entry point.** It has no SRDF override and
  reaches the coupling through the polymorphic `_resize_region_boundaries`.
- **`center_on_summit` (`geometry.py:58`, `dataframe.py:554`) and the motif
  re-centring (`dataframe.py:684-687`) move coordinates with NO SRDF override**,
  leaving attached arrays stale with no error. Verified: the array stayed at
  `1000000-1002048` while the row moved to `1000476-1002524`. 4a-ii should
  probably refuse on both when a positional annotation is present. **Owner has
  not ruled.**
- The coupling arrives by **two** routes, not one: `expand`/`truncate` via
  `_resize_region_boundaries`; `resize`/`bin` do their own subsetting because
  the geometry free functions never call back into the method.

### P1 — CLOSED by owner ruling, 2026-11-12

`subset_by_region` computed its trims in **genomic** coordinates off
`self.region` and handed them to `truncate`, which applies them in the array's
**local data-order** frame. Those coincide only while `is_flipped=False`:
`reverse_strand` sets `starts_0 = length - stops_0` and flips the flag but
leaves `self.region` genomic, so on a flipped array local index 0 is the genomic
*right* edge and the trims land on the wrong ends. It never read
`self.is_flipped` — that was the whole defect. Measured: region `1100-3011`
returned **6 fragments from the wrong side** where 5 is correct.

**Ruling: REFUSE, do not convert** (`fa1a5e3`). `truncate` is correct in its own
frame and is shared by `left_resize`/`right_resize`/`jitter`; the bug was the
caller's frame assumption, and a trace found no live caller that legitimately
subsets a flipped array. The guard is the first statement of
`subset_by_region`, **raises `ValueError` rather than asserting** so `python -O`
cannot strip it, and `on_resize` inherits it.

### A behaviour change 4a-ii WILL make, decided or not

On a frame built with `ref="hg19"`, the **override raises** `ValueError`
(`iter_region_row` drops strand and falls back to the default ref,
`dataframe.py:1052`) while the **hook succeeds**, its output matching the hg38
override in every field but `region.ref`. Deleting the override therefore turns
a refusal into a success. Pinned in the tests and in the frozen manifest as a
divergence, so it cannot happen silently — but nobody has decided it is
*wanted*.

   **The owner is reviewing the design themselves before implementation
   starts** — this phase's design gate is theirs, not a `design-reviewer`
   agent's.

   **Two requirements for the implementation prompt, both earned by the
   previous two phases.** Make a **usage-site trace the opening step**: it is
   what caught Phase 3's polymorphic-dispatch hazard, and its absence is why
   D3's `reorder_columns` regression was found by reading a diff rather than
   by any step in the process. And require **discrimination proved by
   reverting, not argued**. Phase 4 rewrites the SRDF override relationship —
   the same silent-coupling class that bit both previous phases — so it is the
   highest-risk phase for it, not the lowest.
2. **`joblib` → `parallel_apply` consolidation.** Owner decision: **collapse
   the two helpers only, keep `fork`.** Dropping `fork` would close the
   demonstrated deadlock class but costs lambda support and copy-on-write
   frames, and the exposure is no worse than it has always been.
3. **Merge `version_2` → `main`, then tag `2.0.0`.** `main` merges IN at phase
   boundaries; the reverse happens once, at the end.
4. **`lift_over` — its own phase, unscheduled, needs a design first.** The
   target is that liftover should *actually lift the fragment arrays* where
   required. The old "invalidation" answer is marked superseded in the design
   with the four questions a new design must answer. **Interim contract:
   liftover is restricted to `RegionDataFrame`; the SRDF refusal is the
   documented behaviour.**

Deferred with reasons, unchanged: `fragment_matrix` migration (17 live
notebooks, needs its own design), plot submodule, `numba` review, dropping
`intervaltree`, re-exporting `TabixBedReader`, rewriting
`scripts/build_inactive_regions.py`.

## Known and deliberately unaddressed

**`_critical_bed_columns` has become the de-facto schema declaration, and
nothing says so.** One three-element list, `["contig", "start", "stop"]`, now
serves four jobs across eight sites in `dataframe.py`: the declaration
(`:412`), composing `_standard_bed_columns` (`:419`),
**validation/construction** (`:445`, `:449`, `:502`), **display ordering**
(`:422`, `:1259`), and **file output** (`:893` — what `save_as_bed` writes).

The last three are separate contracts that merely coincide today. Editing the
list for one purpose silently changes the other two: deciding BED output
should carry `strand`, or that display should hoist `id`, would quietly change
what `from_bed` accepts as a valid frame.

It acquired the role by accident — `_required_columns` held the schema job,
and when D3 deleted that, `bed_df` and `reorder_columns` were repointed here
because it was the nearest list with the right contents. Not a defect today.
Recorded because it is the shape that becomes one two phases later, and
because the next person to touch it will otherwise assume the coincidence is
intentional.

## Traps — each of these cost real time

- **`cd` into the worktree before any ad-hoc script, then assert
  `'/f10-test-fix/' in fragmentomics_tools.__file__`.** Setting `PYTHONPATH`
  is **not** sufficient: with the shell's cwd at the repo root, `''` precedes
  `PYTHONPATH` on `sys.path` and the import silently resolves to a checkout 59
  commits behind with no `intervals.py`. `make test` is unaffected, which is
  why this is easy to miss.
- **`make test` DOES cover `tests/` now** — `PYTEST_ARGS` is
  `test/ tests/ fragmentomics_tools/` (`Makefile:66`), so no separate run is
  needed. This reversed in October; the old instruction to run
  `PYTEST_ARGS="tests/ -q"` separately is obsolete. `make test-realdata` and
  `make test-equivalence` are still separate targets and are **not** in
  `make test`.
- **Repo-wide greps must exclude `.claude/worktrees/`** (copies inflate counts
  ~3x; that produced five wrong findings). **The inverse also bites:** that
  exclusion also hides the worktree you are working in, so root self-greps at
  the worktree.
- **Reconcile the TOTAL first** when two suite measurements disagree. The
  total is invariant under environment: a matching total means an environment
  difference, a differing total means tests went uncollected. Two separate
  confusions would have been one-step diagnoses with that check.
- **Deleting an attribute requires asking "what reads this?" *before* "does
  the new code work?"** The second question gets asked by default. Only the
  first would have caught `RegionDataFrame.reorder_columns` silently becoming
  a no-op with two live consumers and no test.
- **Suite parity is NOT evidence that an extraction preserves behaviour.**
  Measured: reverting Phase 3's extraction while keeping all tests left **all
  612 pre-existing tests passing**. The suite exercises the method API, which
  both trees satisfy identically, so it was blind to the whole 448-line
  change. Prove discrimination by reverting; stash only production files,
  never the tests, or the new tests are not collected and you learn nothing.
- **Never regenerate a fixture manifest to clear a diff.** A `bioframe` change
  once moved `merge` output by 592 real intervals and was written up in a
  design doc as a deliberate fixture movement. `orientation_manifest.tsv` has
  a `status` column, enforced in the comparison keys, so a pinned defect
  cannot be quietly relabelled as correct.
- **`expand_regions` and `truncate_regions` cannot be thin delegators.** They
  dispatch through `self._resize_region_boundaries()`, which is polymorphic;
  on an SRDF that override is what resizes the attached fragment arrays.
  Calling the `geometry` free function directly bypasses it silently. The free
  functions say so in their docstrings and
  `test_bypass_leaves_fragment_arrays_stale` pins the difference.
- **Agent return channels fail often here.** Seven variants seen: `not_found`
  → delivered, `timeout` → committed, silent death mid-task. **Never record an
  agent as having produced nothing without `git log` + `git status` in its
  worktree.** Two agents in one worktree also race on `.pytest_cache` and
  `make test` — serialise phases.
