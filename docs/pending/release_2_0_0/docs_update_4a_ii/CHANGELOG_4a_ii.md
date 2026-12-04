# CHANGELOG additions/edits for Phase 4a-ii

Verified against the `version_2-4a-ii` worktree at committed HEAD `b3ece21`
(2026-12-04T10:48Z export; see `ROWS.md` for why this patch set is pinned to
the commit rather than the live worktree). All `[Verified]` tags below point
at runnable evidence in `snippets.log`, re-executed in this session with
`PYTHONPATH` set to a clean `git archive` of that commit and
`/home/nathanboley/miniconda3/envs/biomarker_env/bin/python`.

This file is the curated, human-readable diff of *content*. The mechanical
patch that inserts it into `CHANGELOG.md` at the right places is
`CHANGELOG.md.diff` in this directory — apply that one; this file is for
review.

---

## New entries: B31-B34

(same text as `CHANGELOG.md.diff` inserts before the old "Count: 30" line,
which this replaces)

### Phase 4a-ii: positional annotations, not per-class overrides (`34c18cc`, `d8aa783`, `8737d19`)

**B31. `inplace` removed from the geometry family.**
- Removed from `RegionDataFrame`/`SampleAndRegionDataFrame` and `geometry.py`:
  `_resize_region_boundaries`, `center_on_summit`, `center_regions_on_tf_motif`,
  `expand_regions`, `resize_regions`, `truncate_regions`. Passing `inplace=`
  to any of these now raises `TypeError` (unexpected keyword argument).
- Old: `rdf.resize_regions(100, inplace=True)` (no production caller ever
  passed `inplace=True`).
- New: `rdf = rdf.resize_regions(100)`.
- `RegionDataFrame.sort(inplace=...)` is unaffected: `sort` is not in
  `geometry.py` and keeps its pandas-style `inplace`.
- Why: in-place mutation cannot keep a positional annotation (e.g. an
  attached fragment array) consistent with the frame that is mutated out
  from under it. [Verified: see `docs_update/after_4a_ii/snippets.log` §1]

**B32. `SampleAndRegionDataFrame` no longer overrides any geometry method;
calling the `geometry` free function directly now has the same effect as
calling the method.**
- The four SRDF overrides (`_resize_region_boundaries`, `expand_regions`,
  `resize_regions`, `bin_regions_into_windows`) are deleted. Every geometry
  entry point — those four, plus `truncate_regions`, `center_on_summit` and
  `center_regions_on_tf_motif` (seven in all) — now runs the same code on
  `RegionDataFrame` and `SampleAndRegionDataFrame` alike: it discovers any
  column holding a `PositionalAnnotation` (not just a column literally
  named `fragment_array`) and applies `on_resize`, or refuses (B33).
- **Result change:** on `main`/1.5.0, calling `fragmentomics_tools.geometry.resize_regions(srdf, ...)`
  (the free function) directly on an `SampleAndRegionDataFrame` left any
  attached `fragment_array` column stale, silently out of sync with the
  moved regions. It now follows (or refuses), identically to calling the
  `.resize_regions(...)` method. Code that relied on the free-function
  bypass to leave arrays untouched must now detach the annotation column
  first.
- Why: the per-class override meant two implementations of the coupling
  rule, free to drift at the edges; a structural, protocol-based discovery
  cannot go stale that way. [Verified: see `docs_update/after_4a_ii/snippets.log` §5]

**B33. New errors: a positional annotation (e.g. a fragment array) that
cannot follow a geometry move, or `lift_over`, now raises
`AnnotationCannotFollowError` (a `ValueError`) before any row is
transformed.**
- Applies to every `RegionDataFrame`/`SampleAndRegionDataFrame` geometry
  entry point (B32) and to `lift_over` (B34), on any column satisfying
  `fragmentomics_tools.annotation.PositionalAnnotation` (not only a column
  named `fragment_array`). The caller's frame is never partially mutated:
  the check runs on a working copy before any column is assigned back.
- The old per-method SRDF refusals (`expand_regions` unconditional,
  `resize_regions` when any `new_size` exceeded the region) are replaced by
  one structural rule: refuse unless every output row stays within its
  input row's span. `expand_regions(0, 0)` (and any other call whose result
  is contained) is a no-op and never refuses.
- **New errors on `center_on_summit` and `center_regions_on_tf_motif`,
  replacing the old "known limit".** Both move coordinates and previously
  had no SRDF override, so on a frame with fragment arrays attached they
  silently moved the region and left the array at its old extent. They now
  go through the same check: `center_on_summit` raises unless the summit
  was already centred (a same-length move can only stay inside its own
  span when it moves nothing — the owner-ruled D14 placement is the only
  "contained" case there is); `center_regions_on_tf_motif` raises unless
  the search window (`tf_search_width`) was no wider than the original
  region (otherwise the recentred motif can land outside it). [Verified:
  see `docs_update/after_4a_ii/snippets.log` §4, §7]
- `AnnotationCannotFollowError` is a `ValueError` subclass, so callers that
  already caught `ValueError` from these methods keep working, and it is
  picklable (review finding F2 — the first version could not cross a
  `parallel_apply`/`ProcessPoolExecutor` worker boundary without turning
  into `BrokenProcessPool`, or a hang in a plain `multiprocessing.Pool`).
  [Verified: `docs_update/after_4a_ii/snippets.log` §3]

**B34. `lift_over` refuses on any positional annotation, not only a column
named `fragment_array`.**
- Old: the refusal was an `SampleAndRegionDataFrame.lift_over` override,
  keyed on `self.has_fragment_array` (a column literally named
  `fragment_array`). A plain `RegionDataFrame` lifted over unconditionally,
  even one carrying fragment arrays (or any other positional annotation)
  under a different column name.
- New: the override is gone; `RegionDataFrame.lift_over` itself raises
  `AnnotationCannotFollowError` if *any* column satisfies
  `PositionalAnnotation`, regardless of its name or whether the frame is an
  `SampleAndRegionDataFrame`.
- **Result change:** a plain `RegionDataFrame` (not an SRDF) with a
  `RegionFragmentArray` (or other positional annotation) attached under any
  column name lifted over without error on `main`/1.5.0; it now raises.
  [Verified: see `docs_update/after_4a_ii/snippets.log` §6]
- Migration: drop the annotation column, `lift_over`, then re-attach it
  against the new reference — same as the old SRDF guidance, now it
  applies uniformly.

**B35. `SampleAndRegionDataFrame._check_has_fragment_array` raises
`ValueError`, not `AssertionError`, and names the real method.**
- Old: a bare `assert self.has_fragment_array, "...attach_fragment_array(...)..."`,
  which `python -O` stripped, and which named a method,
  `attach_fragment_array`, that does not exist (the real one is
  `attach_fragment_arrays`).
- New: `if not self.has_fragment_array: raise ValueError(...)`, naming
  `attach_fragment_arrays`. Guards `set_fragment_array_weights`.
- Found by the Phase 4a-ii implementation review (finding F4); not part of
  the 4a-ii contract itself, but landed in the same fix round (`a73cb81`),
  observed when this patch set re-checked HEAD immediately before
  finishing (see `ROWS.md`). [Verified: see
  `docs_update/after_4a_ii/snippets.log` §8]

**Count: 35 breaking or result-changing entries (B1–B35).** (was 30)

---

## Edits to existing entries that 4a-ii made false

**B13** (`bin_regions_into_windows` loses `mode`) — the closing sentence
"`SampleAndRegionDataFrame.bin_regions_into_windows` no longer refuses any
mode; it always subsets attached fragment arrays" is now wrong on two
counts: there is no SRDF override left to do the subsetting, and "subsets"
is no longer the right verb for a general `PositionalAnnotation` (not every
annotation is a fragment array). Reworded to describe `on_resize` applied
generically, and to note this never refuses (every window is inside its
parent). See the diff for exact wording.

**Highlights** — added one bullet for the structural-discovery mechanism,
since it is as significant as the existing "Geometry is a module" bullet it
sits next to.

**## New** — the `geometry` bullet's "does **not** update attached fragment
arrays; use the methods there" is now false (B32): deleted and replaced.
The `PositionalAnnotation` bullet's "Nothing applies it yet" is now false
(B32/B33/B34): replaced with what applies it. Added a bullet for the new
`AnnotationCannotFollowError` class.

**## Known limits** — removed the bullet "`center_on_summit` and
`center_regions_on_tf_motif` on a `SampleAndRegionDataFrame` with fragment
arrays attached move the regions but leave the arrays stale, with no
error." This is no longer a known limit; it is now a new error (B33).
