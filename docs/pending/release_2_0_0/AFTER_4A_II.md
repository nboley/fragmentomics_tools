# Statements to change when Phase 4a-ii lands

Drafts written against `version_2` at `734b267`. Each row names the file,
the passage (quoted by its opening words, because line numbers rot), and the
change to make. Paths are relative to `docs_update/` for the drafts in this
directory, and to the repo root for anything else.

The 4a-ii scope comes from the EM brief, not from the repo. **[Unverified]**
At `734b267`, no file mentions `can_widen`, and `HANDOFF_NEXT.md` still says
the 4a-ii gate is shut pending the `shrink_only` decision. Check the landed
code before you apply each row. Where the right wording depends on how 4a-ii
was built, the row says so.

## 1. Delete the four SRDF geometry overrides

The four are `SampleAndRegionDataFrame._resize_region_boundaries`,
`bin_regions_into_windows`, `expand_regions` and `resize_regions`. Layer 2
then finds positional annotations itself.

| File | Passage | Change |
|---|---|---|
| `proposed/CLAUDE.md` | entry-points table, row "Resize / pad regions … the *methods*; on an SRDF the `geometry` free functions skip the fragment-array coupling" | Delete the caveat. Keep it only if the free functions still bypass discovery. |
| `proposed/CLAUDE.md` | trap "`subset_by_region` REFUSES a flipped array", sentence ending "through every SRDF geometry override" | Change to "through every geometry op". Check that `on_resize` still delegates to `subset_by_region`. |
| `proposed/CLAUDE.md` | trap "`test/fixtures/srdf_differential_manifest.tsv` is a frozen reference", "captured from the override path" / "the layering refactor deletes the override code that is currently the only reference" | Change to past tense: the override code is deleted, and the manifest is now the only reference. |
| `proposed/API_DOCUMENTATION.md` | `SampleAndRegionDataFrame` **Methods** | Remove `_resize_region_boundaries`, `bin_regions_into_windows`, `expand_regions`, `resize_regions`. Re-run `verify/check_api_doc.py` (fix its name regex to allow digits first). |
| `proposed/API_DOCUMENTATION.md` | `SampleAndRegionDataFrame` **Description**, "The geometry overrides keep attached fragment arrays in step … call the methods, not the `geometry` free functions" | Rewrite: geometry ops find positional annotations and refuse up front or apply `on_resize`. |
| `proposed/API_DOCUMENTATION.md` | `geometry.py` intro, "Called directly on a `SampleAndRegionDataFrame`, they do **not** update attached fragment arrays" | Delete, or invert if the free functions now apply the hook. |
| `proposed/API_DOCUMENTATION.md` | `PositionalAnnotation` description, "Nothing in the geometry layer applies it yet." | Replace with what layer 2 now does (discovery, refusal, hook). |
| `proposed/API_DOCUMENTATION.md` | `SampleAndRegionDataFrame.expand_regions` / `resize_regions` refusal notes | Move to the `RegionDataFrame` entries, worded as "raises if a positional annotation column is present and the op widens". |
| `CHANGELOG_2.0.0.md` | B13, "`SampleAndRegionDataFrame.bin_regions_into_windows` no longer refuses any mode; it always subsets attached fragment arrays." | Change "subsets" to "applies `on_resize`". The user-visible result should match; confirm against the frozen manifest. |
| `CHANGELOG_2.0.0.md` | **New**, geometry bullet, "Calling them directly on a `SampleAndRegionDataFrame` does **not** update attached fragment arrays" | Delete or invert (as above). |
| `CHANGELOG_2.0.0.md` | **New**, annotation bullet, "Nothing applies it yet." | Replace with what applies it. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | Phase 4 table, rows **4a-i** ("stay the code that runs") and **4a-ii** ("GATE SHUT") | Mark 4a-ii DONE with its commits. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "The reference is now frozen as DATA", "Both the override path and the hook path are asserted against it" | Only the hook path remains. The live-vs-live differential (`TestOnResizeMatchesSrdfOverrides`) is gone. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "### Call sites: the design's list of four is INCOMPLETE" | Close it, or say what 4a-ii did for `truncate_regions` (the fifth entry point) and the two dispatch routes. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | trap "`expand_regions` and `truncate_regions` cannot be thin delegators" (names `test_bypass_leaves_fragment_arrays_stale`) | Probably obsolete: once layer 2 does discovery, the free function and the method agree. Check what happened to that test. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "What is done" row **Phase 4a-i**, "Nothing applies the protocol yet — the four SRDF overrides still run." | Add a 4a-ii row and cut this sentence. |
| repo `fragmentomics_tools/geometry.py` docstrings (code, not a doc) | `expand_regions` "Same dispatch hazard", `truncate_regions` "SILENTLY SKIPS fragment-array resizing", `check_nonneg_resize_amounts` "cannot delegate to each other" | Out of scope for docs, but the 4a-ii author must update them. |
| repo `fragmentomics_tools/annotation.py` module docstring | "Nothing applies it yet: the SRDF geometry overrides in `dataframe.py` are still the code that runs." | Same: code docstring, for the 4a-ii author. |

## 2. Drop `inplace` from the geometry family

| File | Passage | Change |
|---|---|---|
| `proposed/API_DOCUMENTATION.md` | signatures with `inplace`: `RegionDataFrame._resize_region_boundaries`, `center_on_summit`, `expand_regions`, `resize_regions`, `truncate_regions`, both `_resize_region_boundaries` entries, and the `geometry.py` functions `center_on_summit`, `expand_regions`, `resize_regions`, `truncate_regions` | Remove `inplace`. |
| `proposed/API_DOCUMENTATION.md` | `center_regions_on_tf_motif(…, inplace: bool, …)` and `sort(self, inplace)` | **Undecided:** the brief says "the geometry family". Check whether these two count. `sort` is not in `geometry.py`. |
| `CHANGELOG_2.0.0.md` | Breaking changes | Add an entry. Old: `rdf.resize_regions(n, inplace=True)` (and expand/truncate/center). New: `rdf = rdf.resize_regions(n)`. Passing `inplace=` raises `TypeError`. Why: in-place mutation cannot keep positional annotations consistent. Then update the **Count** line (30 → 31). |
| `CHANGELOG_2.0.0.md` | B21, B22 wording | No `inplace` mention today; no change needed. |

## 3. `center_on_summit` and `center_regions_on_tf_motif` get a containment check

| File | Passage | Change |
|---|---|---|
| `CHANGELOG_2.0.0.md` | **Known limits**, second bullet, "`center_on_summit` and `center_regions_on_tf_motif` on a `SampleAndRegionDataFrame` with fragment arrays attached move the regions but leave the arrays stale" | Remove it. Add a **New errors** entry: on a frame with fragment arrays attached, both raise `ValueError` when a moved region is not contained in the original. The exact rule (which rows, which message) depends on the code; quote the landed message. |
| `CHANGELOG_2.0.0.md` | B14 (`center_on_summit` moves minus-strand even rows) | Add one sentence: with arrays attached, the same call may now refuse. |
| `proposed/API_DOCUMENTATION.md` | `RegionDataFrame.center_on_summit` and `center_regions_on_tf_motif` entries | Add the refusal. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "Call sites" bullet on `center_on_summit` … "4a-ii should probably refuse on both when a positional annotation is present. **Owner has not ruled.**" | Record the ruling and the commit. |

## 4. Rename `shrink_only` → `can_widen` (inverted)

`RegionFragmentArray.shrink_only = True` becomes `can_widen = False`.

| File | Passage | Change |
|---|---|---|
| `proposed/API_DOCUMENTATION.md` | `PositionalAnnotation` **Members**, "`shrink_only: ClassVar[bool]` — True means the annotation can only narrow" | `can_widen: ClassVar[bool]` — False means the annotation can only narrow onto a sub-region of its current one. |
| `proposed/API_DOCUMENTATION.md` | `RegionFragmentArray` **Class attributes**, "`shrink_only = True`" | `can_widen = False`. |
| `CHANGELOG_2.0.0.md` | **New**, annotation bullet, "(`shrink_only = True`, `on_resize`)" | `(can_widen = False, on_resize)`. Not a breaking change against 1.5.0: `shrink_only` never shipped in a release. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "What is done", Phase 4a-i row, "gains `shrink_only = True`" | Keep as history, or add "(renamed `can_widen = False` in 4a-ii)". |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "### OPEN: `shrink_only` cannot express the refusals — this gates 4a-ii" and its "**Recommended (not yet ruled on)**" paragraph | Close it with the ruling, or delete it. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | Phase 4 table, 4a-ii "needs the `shrink_only` decision below" | Mark resolved. |

## 5. Generalise the `lift_over` refusal to any positional annotation

| File | Passage | Change |
|---|---|---|
| `proposed/API_DOCUMENTATION.md` | `SampleAndRegionDataFrame.lift_over` — "Refuse to lift over an SRDF that still has fragment arrays attached." | Reword to "any positional-annotation column". If the refusal moves to `RegionDataFrame.lift_over`, move the note there and drop the SRDF entry. |
| `proposed/API_DOCUMENTATION.md` | `RegionDataFrame.lift_over` — "The only operation that changes `ref`." | Add: raises `ValueError` if any column holds a `PositionalAnnotation`. |
| `CHANGELOG_2.0.0.md` | Breaking changes | Add an entry only if a frame that lifted over on 1.5.0 now raises (e.g. a plain `RegionDataFrame` carrying a `fragment_array` column). The SRDF-with-arrays refusal already existed on `main`, so that case is not new. Update the **Count** line. |
| `proposed/docs/pending/HANDOFF_NEXT.md` | "What is left" item 4, "Interim contract: liftover is restricted to `RegionDataFrame`; the SRDF refusal is the documented behaviour." | Change to the generalised refusal. |
| `proposed/docs/pending/dataframe_critical_review.md` | none | No change. |

## Not affected by 4a-ii

- `proposed/docs/architecture/interval_api_design.md` and
  `proposed/docs/architecture/bedtools_equivalence.md`: no statement depends
  on the overrides, `inplace`, `shrink_only` or `lift_over` scope. The one
  `lift_over` mention (Phase 1 step 0 note) stays true.
- `proposed/docs/pending/dataframe_critical_review.md`.
- Every suite figure: they change anyway. Fill them from a fresh measurement
  (the `TODO(EM)` markers in `proposed/CLAUDE.md` and `HANDOFF_NEXT.md`).
- API_DOCUMENTATION.md SRDF description (added by r2 doc fix 2026-12-04): the 'Exceptions: center_on_summit and center_regions_on_tf_motif ... leave the arrays at their old extent' sentence becomes FALSE after 4a-ii — they go through layer 2 and refuse an out-of-span move with AnnotationCannotFollowError. Rewrite it; also drop 'the geometry overrides' wording since the overrides are deleted.
