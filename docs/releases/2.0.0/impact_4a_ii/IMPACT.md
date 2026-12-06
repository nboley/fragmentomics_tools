# Phase 4a-ii external-caller impact — fragmentomics_tools 2.0.0

Scope: ONLY the behavior 4a-ii added on top of what `snippet_validation.md` /
`external_callers.md` already checked (B1–B30, run against `version_2` at
`734b267`). Does not re-report any B-numbered finding. Read-only: no
repository file was edited to produce this report.

**Premise check on the task's own list.** "`inplace` removed from the
geometry family ... `bin_regions_into_windows` ... — confirm the list":
[Verified] `bin_regions_into_windows` never had an `inplace` parameter at
4a-ii's own base commit (`748be0e`, `version_2` post-B13) — `git show
748be0e:fragmentomics_tools/dataframe.py` lines 1030–1032 show only
`(self, window_size, stride=None)`, and the free function in `geometry.py`
at that commit takes only `(rdf, window_size, stride=None)`. 4a-ii did not
remove anything from it; it only added the `@_follows_annotations`
decorator (`fragmentomics_tools/geometry.py:495`). The task's premise is
wrong on this one item; the other six names (`expand_regions`,
`resize_regions`, `truncate_regions`, `center_on_summit`,
`center_regions_on_tf_motif`, `_resize_region_boundaries`) are correct —
confirmed by diffing `748be0e..HEAD` in the worktree (every `inplace:
bool = False` parameter and its `if inplace: ...` branch is gone).

**Worktree is a moving target.** [Verified] Branch `version_2-4a-ii` moved
from `b3ece21` to `a73cb81` (two more commits, "review F3/F4/F7" and
"F4: `_check_has_fragment_array` raises `ValueError`") during this review,
and the worktree additionally carries an **uncommitted** diff to
`fragmentomics_tools/geometry.py` (`_apply_geometry`'s parent-row lookup
changed from a helper column to `rdf.index.get_indexer(out.index)`) and two
test files, as of 2026-12-04 10:57 UTC. None of these changes touch the
signatures or refusal semantics analyzed below — confirmed by reading each
diff — so the findings in this report hold against both the commit and the
uncommitted state. Pin: commit `a73cb81` + the geometry.py/test diff quoted
above.

## Method

Same two-pass method as the pre-release check (ripgrep + a `.ipynb`-JSON
source-cell scanner, archive/backup/duplicate paths excluded by the same
heuristic), but with three differences from that check, per the task:

1. **`fragmentomics_tools` itself is included** (`scripts/`, the package,
   `background_model/`, `tests/`) — the pre-release scanner explicitly
   excluded it. New patterns target the 4a-ii changes specifically:
   `inplace=` on the six affected methods, plus "any call" to all seven
   (`expand_regions`, `truncate_regions`, `resize_regions`,
   `bin_regions_into_windows`, `center_on_summit`,
   `center_regions_on_tf_motif`, `lift_over`) and to `attach_fragment_arrays`,
   to hand-check positional-argument counts and SRDF/fragment-array context
   around every hit (a regex alone cannot tell "the SRDF this was attached
   to" from "an unrelated `rdf`built fresh three cells later").
2. Scanner/scratch scripts and raw output live under
   `/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/scripts/`
   and `raw_hits.json` (4,252 raw hits before archive filtering).
3. Repos searched: `fragmentomics_tools`, `biomarker-projects`, `biomarker`.
   [Verified] Every other repo under `/home/nathanboley/src`
   (`biomarker-pipeline`, `claude-*`, `conda_packaging`, `datamanifest`,
   `dotfiles`, `fragmentomics`, `fragments_h5`, `karius-CNV-detection`,
   `pipeline_b`, `rs_test`, `service_client`, `specialized-agents`,
   `autonomous_test`, `batch-run-spec`) has **zero** matches for
   `fragmentomics_tools` in any `.py`/`.ipynb`. `biomarker` imports
   `fragmentomics_tools` in 21 live files (`transcription_factor_binding/`,
   `human/peak_to_trough.py`). [Verified] It was not excluded from the
   pre-release scan either — that scanner's only exclusions were
   `fragmentomics_tools` itself and `.claude/worktrees/`, per its own
   method note — so its "0 live `.py` breaks" conclusion already covered
   `biomarker` for B1–B30; it just had no narrative callout there because
   none of its 21 files happen to call any of those 30 names. Re-checked
   here for the 4a-ii-specific changes only (below).

## C1 — `inplace=` keyword removed

`.(expand_regions|truncate_regions|resize_regions|center_on_summit|
center_regions_on_tf_motif|_resize_region_boundaries)\([^)]*\binplace\s*=`
over all three repos, `.py` and `.ipynb` source cells.

**0 matches anywhere** — live, archived, or in fragmentomics_tools's own
scripts/tests. [Verified] (`raw_hits.json` has no `inplace_kw` entries at
all; the six pandas-looking `inplace=True` hits in `biomarker` and the one
in `biomarker-projects` are `df.dropna(/.fillna(/.replace(/.drop(
inplace=True)` — plain pandas calls, confirmed by reading each line, not a
fragmentomics_tools geometry call).

| Category | .py | notebooks |
|---|---|---|
| breaks (TypeError) | 0 | 0 |

## C2 — `inplace` positional-slot reuse (silent, not a TypeError)

The dangerous case the task calls out explicitly: `inplace` was the 3rd
positional parameter of `expand_regions`/`truncate_regions` and is now
`strand_aware`; it was the 2nd positional parameter of `resize_regions` and
is now `discard_invalid_resizes`. A caller that passed it positionally
would not get a `TypeError` — the call would silently do something else.

Checked every live call to `resize_regions`/`expand_regions`/
`truncate_regions` (358 + 63 + 27 = 448 live call sites) for a 2nd
(`resize_regions`) or 3rd (`expand_regions`/`truncate_regions`) positional
argument, via a small arg-splitter over each call's snippet
(`scripts/positional_risk.py`).

**0 matches.** [Verified] Every live call either passes one positional
argument (the size/amount) with everything else by keyword
(`discard_invalid_resizes=True` is the house style — it appears in essentially
every `resize_regions` call in `biomarker-projects`/`biomarker`), or two
positionals to `expand_regions`/`truncate_regions` that are `left_amt,
right_amt` (unaffected — those are positions 1 and 2 in both old and new
signatures). The two `expand_regions(2048, 2048)` hits found
(`biomarker-projects/projects/ibd_consolidated/functional_elements/tss/
MVP_TSS_analysis.ipynb` cell4:L21, and dead code at
`fragmentomics_tools/fragmentomics_tools/bias_correction/train.py:51`) are
both exactly 2 positionals — safe.

| Category | .py | notebooks |
|---|---|---|
| silent semantic change | 0 | 0 |

## C3 — SampleAndRegionDataFrame geometry overrides deleted

The four deleted overrides (`bin_regions_into_windows`,
`_resize_region_boundaries`, `expand_regions`, `resize_regions`) plus the
two methods that **never had an override** (`center_on_summit`,
`center_regions_on_tf_motif` — confirmed by their absence from
`dataframe.py`'s pre-4a-ii `SampleAndRegionDataFrame` class, which is itself
worth noting: those two previously moved an SRDF's coordinates **without
touching its fragment arrays at all, silently**, a latent correctness bug
4a-ii fixes by routing them through the same `_apply_geometry` check) are
replaced by generic positional-annotation discovery
(`fragmentomics_tools/geometry.py:_positional_columns`,
`:_apply_geometry`). The caller-visible question: does any live `SRDF` with
an attached `fragment_array` column call one of the seven affected methods
*after* `attach_fragment_arrays`?

**Search:** every live `.py`/`.ipynb` with an `attach_fragment_arrays(` call
(154 files: 106 `.py`, 48 `.ipynb`), checked for (a) any of the seven
methods called on a variable literally containing `srdf` anywhere in the
repo, and (b) cell/line-order analysis for every file with both an attach
and a geometry call, to separate "this SRDF, after attach" from "an
unrelated fresh `RegionDataFrame` built later in the same notebook" (the
dominant pattern — `rdf`/`jaspar_rdf`/`tss_rdf`/`ctcf_rdf` etc. are routinely
rebuilt from scratch via `build_ctcf_binding_sites()`/`RegionDataFrame.
from_bed(...)` well after an unrelated, earlier `attach_fragment_arrays`
call in the same notebook).

| Repo | File | Line | Call | Category | Evidence |
|---|---|---|---|---|---|
| biomarker-projects | `projects/ibd_consolidated/ibd_analysis/fragmentomics/MVP_ctcf_analysis.ipynb` | cell73:L3 | `tmp = srdf.resize_regions(256)` | **unaffected** | [Verified] `srdf` (cell16, `srdf_raw.filter_outlier_counts(10)`) carries 128bp regions (built at cell8, `resize_regions(128)`); `resize_regions(256)` **widens**. `RegionFragmentArray.can_widen = False` (`fragment_array/fragment_array.py:1332`), so both the deleted SRDF override (`(self.region_lengths < new_size).any()` → `ValueError`, read from the pre-4a-ii `dataframe.py`) and the new `_apply_geometry` containment check (`geometry.py:115-121` → `AnnotationCannotFollowError`, a `ValueError` subclass per `annotation.py:62`) **raise** on this exact call. Same outcome (cell crashes) before and after 4a-ii; only the exception subtype and message text change. |
| fragmentomics_tools (internal, dead) | `fragmentomics_tools/bias_correction/data.py:112` | 112 | `srdf = srdf.bin_regions_into_windows(TILE_REGION_SIZE, mode="exact")` | **pre-existing break, not a 4a-ii regression** | [Verified] `attach_fragment_arrays` at line 88 precedes this call, so it WOULD exercise the SRDF-coupling path — but `mode=` was removed by **B13**, already landed on `version_2` at `734b267`, before 4a-ii. This call already raises `TypeError: unexpected keyword argument 'mode'` on `version_2` regardless of 4a-ii. [Verified] `bias_correction/` is confirmed dead: `grep -rl bias_correction` across the whole repo finds only this package's own files plus two docstring/comment mentions (`background_model_core.py:3`, `dataframe.py:2267,2286`) — nothing imports it. CLAUDE.md independently calls it "v1 and superseded," "known-broken." |
| fragmentomics_tools (internal) | `scripts/capture_orientation_fixtures.py` | 251, 263, 278 | `srdf.resize_regions(1024)`, `srdf.bin_regions_into_windows(512, mode="valid")`, `srdf_reindexed.resize_regions(1024)` | **not a caller-impact finding** | [Verified] This exact file was *part of 4a-ii's own commits* (`748be0e..HEAD` diff, 69 lines) — the worktree's copy no longer has `mode=` and exercises the new annotation hook on purpose (its own docstring says so: "since Phase 4a-ii runs through the layer-2 annotation hook rather than SRDF overrides"). `main`'s copy of this file is **byte-identical to the merge-base** (`git diff $(git merge-base main version_2-4a-ii) main -- scripts/capture_orientation_fixtures.py` → empty), so a clean `--no-ff` merge replaces it with the already-fixed version automatically. Listed here only so it isn't mistaken for a live break by a future reader of `raw_hits.json`. |

No other live hit (of the 106 `.py` + 48 `.ipynb` files with an
`attach_fragment_arrays(` call) has a geometry call that lands on the
attached SRDF — every other co-occurrence is a geometry call on an
unrelated, freshly-built `RegionDataFrame` earlier or later in the same
file (verified file-by-file; see `scripts/notebook_order_check.py` output
and the manual per-file grep transcript in this session). The free
functions in `geometry.py` are never called directly (`from
fragmentomics_tools.geometry import resize_regions` et al. or
`geometry.resize_regions(...)`-style calls): **0 matches** in any repo.

| Category | .py | notebooks |
|---|---|---|
| breaks (new TypeError/AttributeError) | 0 | 0 |
| raises (new, on real data, vs. silent-wrong before) | 0 | 0 |
| raises (same outcome as before 4a-ii, different exception subtype) | 0 | 1 line / 1 file |
| changes result silently | 0 | 0 |
| unaffected | 104 files (102 after excluding the 2 above) | 47 files |

## C4 — `lift_over` refuses on any attached positional annotation

`.lift_over(` across all three repos: **7 matches, all live, all inside
`fragmentomics_tools`'s own test suite** (`test/test_dataframe.py:129`,
`test/test_sdf_findings.py:213,219,235`, `test/test_region_dataframe_ops.py:
439,454`) plus one in `dataframe.py` itself (`*args, **kwargs` forwarding,
not a call site). [Verified] **Zero external callers** (`biomarker`,
`biomarker-projects`) call `lift_over` at all.

| Category | .py | notebooks |
|---|---|---|
| breaks / raises / changes | 0 | 0 |

## C5 — `expand_regions(0, 0)` is now a no-op

Previously: on an SRDF with `fragment_array` attached, the deleted override
raised `ValueError` **unconditionally**, even for a (0, 0) call that moves
nothing. Now: `_apply_geometry`'s containment check passes trivially (no
row leaves its own span), so the call succeeds. Searched every live
`expand_regions` call (63 `.py` + notebook hits) for literal `(0` /
`(0,`/`( 0` first-argument text.

**0 matches** anywhere (live or archived) call `expand_regions(0, ...)`.
[Verified] — no caller is affected in either direction.

| Category | .py | notebooks |
|---|---|---|
| newly-succeeds where it used to raise | 0 | 0 |

## Totals

| Category | .py breaks | .py raises(new) | .py silent-change | notebook breaks | notebook raises(new) | notebook silent-change |
|---|---|---|---|---|---|---|
| C1 inplace= keyword | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 inplace positional reuse | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 SRDF override deletion | 0 | 0 | 0 | 0 | 0 | 0 (1 flagged, verified same outcome as before) |
| C4 lift_over refusal | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 expand_regions(0,0) no-op | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **0** | **0** | **0** | **0** | **0** | **0** |

Raw "any call" mention counts (context, not impact — the overwhelming
majority are plain `RegionDataFrame` calls unrelated to fragment arrays,
with no `inplace` use of any kind):

| API | live .py lines (files) | live notebook lines (files) |
|---|---|---|
| `resize_regions` | 87 (49) | 271 (43) |
| `expand_regions` | 3 (2) | 60 (18) |
| `truncate_regions` | 2 (2) | 25 (10) |
| `center_on_summit` | 8 (3) | 17 (17) |
| `center_regions_on_tf_motif` | 21 (21) | 30 (17) |
| `bin_regions_into_windows` | 7 (4) | 0 (0) |
| `lift_over` | 7 (4, all library-internal tests) | 0 (0) |
| `attach_fragment_arrays` | 139 (106) | 340 (48) |

2 notebooks (`methylation_assay_dev/notebooks/BTD-15.ipynb`,
`BTD-14.ipynb`) still fail `json.load` (pre-existing merge-conflict markers,
same two files `external_callers.md` already flagged) — not counted either
way, consistent with the pre-release report.

## Migration patches for live `.py` breaks

**None.** No live `.py` file breaks, newly raises, or silently changes
result because of Phase 4a-ii. No `<repo>_<file>.diff` files are included
in this directory for that reason — there is nothing to migrate.

If the owner wants `fragmentomics_tools/fragmentomics_tools/bias_correction/
data.py` brought in line anyway (it is dead code, per CLAUDE.md, and already
broken independent of 4a-ii — see C3's table), that is a B13 migration, not
a 4a-ii one, and conflicts with the standing "do not build on
`bias_correction/`" guidance; flagging rather than patching it.

## What's new relative to the pre-release check

- **`biomarker` imports `fragmentomics_tools` in 21 live files** and is
  exercised against the 4a-ii changes here for the first time (it was
  already covered, silently, by the B1–B30 scan — see above). None of its
  21 files break under any of C1–C5.
- The one notebook flagged under C3 (`MVP_ctcf_analysis.ipynb`) is a
  genuinely new static-analysis hit this report's method produces that the
  pre-release check's method would not have, because that check did not
  target `attach_fragment_arrays`-then-geometry ordering at all — but it
  resolves to "unaffected" on inspection, not a regression.
