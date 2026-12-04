# Changes — `dataframe_layering_design.md`, reconciliation after 4a-ii (2026-12-04)

Draft only, not committed anywhere. Target doc: the worktree's
`docs/pending/dataframe_layering_design.md` at `version_2-4a-ii` HEAD
`b3ece21`. Evidence for "code does X" claims is read directly from
`git show b3ece21:<path>` (a clean checkout of the committed tree, not the
working copy, which carries an uncommitted, not-yet-landed WIP diff — see
`OPEN.md`). This reconciliation closes finding F10 and design-divergence
table rows D1-D5 from `/efs/analytics/nathanboley/em_evidence/version_2/4a_ii_review.md`,
plus one bypass-hazard passage (D4-adjacent, found during verification, not
separately numbered in the review).

Every row below was checked against the committed code before being written.
Where the review and the code disagreed, the code's text is what is quoted.

1. **D1 — containment "parent looked up by index" is wrong; it is by
   position.** Rewrote the single mention of parent lookup (in the new
   "Discover/Snapshot/Refuse/Hook" steps, step 3) to say the parent is found
   by the carried row *position*, and to state why: a duplicated or
   non-monotonic index must not misattribute a row.
   Evidence: `git show b3ece21:fragmentomics_tools/geometry.py` —
   `_apply_geometry` sets `work[_PARENT_POS] = np.arange(len(rdf))` before
   calling `compute`, and looks the parent up as
   `parent = out[_PARENT_POS].to_numpy()`, never `out.index`.

2. **D2 — order is "discover" first, not "snapshot -> compute -> discover".**
   Rewrote step 1 of the four-step list as "Discover, first," and reordered
   the list so discovery precedes the snapshot/compute step, matching the
   code's actual control flow and explaining the early-return consequence
   (a frame with no annotation columns skips straight to `compute`).
   Evidence: `git show b3ece21:fragmentomics_tools/geometry.py` —
   `_apply_geometry`'s first statement is
   `columns = _positional_columns(rdf)`; the snapshot (`old_start`,
   `old_stop`, `work[_PARENT_POS] = ...`) and the `compute(work)` call come
   after it, guarded by `if not columns: return compute(rdf)`.

3. **D3 — "refusal happens up front" is true only for the containment check;
   P1 and the motif strand-flip refusal happen inside the hook, as plain
   `ValueError`.** Rewrote step 3 to say explicitly that only the
   containment check is up-front and typed (`AnnotationCannotFollowError`),
   and added a clause to step 4 stating that an annotation may still refuse
   *inside* `on_resize` with an ordinary `ValueError`, and that this is safe
   because hooks are pure and the caller's original frame is never touched.
   Evidence: `git show b3ece21:fragmentomics_tools/geometry.py` — the
   containment check and `raise AnnotationCannotFollowError(...)` happen
   before the hook loop; the hook loop itself
   (`out[col] = [v.on_resize(r) ... for v, r in zip(...)]`) is where
   `RegionFragmentArray.on_resize` -> `subset_by_region`'s `is_flipped` guard
   (a plain `raise ValueError`, `git show b3ece21:fragmentomics_tools/fragment_array/fragment_array.py`,
   `subset_by_region`) would fire.

4. **F10(a) — a `None` or non-annotation value in an annotation column now
   passes through untouched, where the old overrides raised.** Added one
   sentence to step 4: "A value that is `None`, or a plain scalar sharing a
   column with annotations, passes through unchanged."
   Evidence: `git show b3ece21:fragmentomics_tools/geometry.py` — the hook
   list comprehension is `v.on_resize(r) if isinstance(v, PositionalAnnotation) else v`,
   so a non-protocol value (including `None`) is carried through as-is
   rather than raising.

5. **F10(b) — the protocol is not SRDF-specific or tied to a column named
   `fragment_array`.** Added a paragraph after the four-step list stating
   that any `RegionDataFrame` subclass, and any column name, is discovered
   identically.
   Evidence: `git show b3ece21:fragmentomics_tools/geometry.py` —
   `_positional_columns` iterates `rdf.columns` and checks `isinstance`,
   with no reference to `SampleAndRegionDataFrame` or to the literal string
   `"fragment_array"` anywhere in `geometry.py`.

6. **D5 / the "REMOVED" list — the whole "hardest problem" section described
   `shrink_only`, the four live SRDF overrides, and "GATE SHUT"/"not yet
   implemented" framing for 4a-ii.** Rewrote the entire section (the OPEN/
   RESOLVED/SUPERSEDED analysis box on refusal shapes, the "call sites"
   paragraph and its INCOMPLETE box, the Protocol code block, the "Contract
   APPROVED... not yet implemented" box, the four numbered rules, and the
   trailing "protocol EXISTS; nothing applies it yet" box) into one
   present-tense description: `can_widen` (not `shrink_only`), seven entry
   points through one mechanism, no SRDF overrides. The supersession-chain
   framing (OPEN -> RESOLVED -> SUPERSEDED, dated boxes layered on top of
   each other) is removed per the task's "describe the design as built, not
   how it got there"; the still-useful rationale (why a per-method
   "does this widen?" predicate failed, illustrated by the `mode="exact"`
   overhang) is kept as plain prose, not a dated box.
   Evidence for every code claim in the rewritten section: `git show
   b3ece21:fragmentomics_tools/annotation.py` (`can_widen: ClassVar[bool] = False`,
   no `shrink_only`); `git show b3ece21:fragmentomics_tools/geometry.py`
   (`_positional_columns`, `_apply_geometry`, `_follows_annotations`, and
   the five decorated free functions); `git show
   b3ece21:fragmentomics_tools/dataframe.py` — `SampleAndRegionDataFrame`
   (lines 1352-1617 at that commit) defines no `expand_regions`,
   `resize_regions`, `_resize_region_boundaries` or
   `bin_regions_into_windows`; `RegionDataFrame.center_on_summit` (line 602)
   and the five geometry delegators (lines 991-1044) all call the
   `geometry.py` free function directly with no `inplace` argument;
   `center_regions_on_tf_motif`'s `recentre` closure (line 739) and its
   `_apply_geometry(self, recentre, "center_regions_on_tf_motif")` call
   (line 749) confirm the seventh entry point and that it passes strand
   through (`frame["strand"] = "+"` / `"-"`, lines 745-746).

7. **`lift_over` section — "SRDF now refuses" and "Not yet implemented... on
   `has_fragment_array` until 4a-ii lands" are both stale.** Rewrote the
   opening sentence of "`lift_over` is a third category" to describe the
   refusal generically (no SRDF framing), and replaced the "2.0.0: refuse.
   2.1+: lift" box's status line with a present-tense statement that the
   refusal is implemented once on `RegionDataFrame.lift_over`, using the
   same `_positional_columns` discovery as geometry, not keyed on
   `has_fragment_array`.
   Evidence: `git show b3ece21:fragmentomics_tools/dataframe.py`,
   `RegionDataFrame.lift_over` (line 864) — calls
   `from fragmentomics_tools.geometry import _positional_columns; columns =
   _positional_columns(self)` and raises `AnnotationCannotFollowError` if
   `columns` is non-empty; no `has_fragment_array` reference in the method,
   and no override of `lift_over` on `SampleAndRegionDataFrame`.

8. **Phase 3 note — "`expand_regions` and `truncate_regions` cannot be thin
   delegators... the free functions are a live hazard... skip the
   coupling" is no longer true.** This was not in the review's D1-D5/F10
   list, but follows directly from F10(b)'s code evidence: the override
   this passage depends on ("`self._resize_region_boundaries()`... is
   polymorphic: when self is an SRDF, the override runs") no longer exists.
   Rewrote the box to past tense, stating that 4a-ii removed exactly the
   override this passage warned about, and that the method and the free
   function now take an identical path, pointing at the replacement test.
   Evidence: `git show b3ece21:fragmentomics_tools/dataframe.py`,
   `RegionDataFrame.expand_regions`/`truncate_regions` (lines 1004, 1017) —
   both are now plain delegators to the decorated `geometry.py` free
   functions, not calls to a polymorphic `self._resize_region_boundaries()`;
   the review's deleted-test table (`4a_ii_review.md` §2) records
   `test_bypass_leaves_fragment_arrays_stale` as deleted and replaced by
   `test_free_functions_take_the_same_path` ("Approved" deletion, not a gap).

9. **Phase 4 header status box — "4a-i done, 4a-ii approved but not yet
   implemented" rewritten to "done."** Replaced the whole status box with a
   present-tense paragraph naming what changed (`can_widen` not
   `shrink_only`, overrides deleted, `inplace` gone, `lift_over`
   generalised) and where 4b still sits (deferred post-merge). Removed the
   two "SCOPE REDUCED" / "Partially superseded" boxes immediately below it:
   both describe `lift_over`'s scope moving in and out of Phase 4 over time,
   which is now moot — the final state is stated once, in the rewritten
   `lift_over` section (row 7) and in the status paragraph.
   Evidence: same as row 6, plus `git log --oneline` on the worktree
   showing `34c18cc`, `d8aa783`, `8737d19` as the 4a-ii commits, and
   `7035269`, `b3ece21` as the two post-review fix commits (see row 10).

10. **"PHASE 4 CUT INTO THREE" table, 4a-ii row — "Contract APPROVED...
    Implementation not started" rewritten to "DONE."** Updated the row to
    name the three 4a-ii commits and the two review-driven fix commits.
    Evidence: `git -C <worktree> log --oneline -15` — `34c18cc` ("4a-ii (c):
    drop `inplace` from the geometry family"), `d8aa783` ("4a-ii (a)+(b):
    layer-2 annotation hook; delete the four SRDF overrides"), `8737d19`
    ("4a-ii (d): lift_over refuses on any positional annotation"),
    `7035269` ("Restore TestOrientationCrossProcessDeterminism (review
    F1)"), `b3ece21` ("Make AnnotationCannotFollowError picklable (review
    F2)"); `4a_ii_review.md` F1/F2 rows and §5 grade ("B+. A- after F1 ...
    and F2").

11. **"Still open" — the `center_on_summit`/`center_regions_on_tf_motif`
    array-staleness box rewritten from "RULED, owner decision 2026-12-04" to
    "Fixed."** Collapsed the two stacked boxes (the 2026-11-20 problem
    statement and the 2026-12-04 ruling) into one past-tense paragraph:
    both methods now route through the containment check, so the hazard the
    first box described no longer exists in the shipped code.
    Evidence: same code evidence as row 6 (`center_on_summit` and
    `center_regions_on_tf_motif` both reach `_apply_geometry`).

12. **`inplace=` precedent note — "Not yet implemented: `center_on_summit`
    still takes `inplace`" rewritten to "done," and the open question
    surfaced explicitly.** Rewrote the forward note under "Decisions" to
    state plainly that 4a-ii removed `inplace` from the whole geometry
    family, and added that this removes the only cited precedent for the
    still-unbuilt annotation-source `inplace=` convention (Phase 4b), which
    now needs to be re-argued rather than assumed. Also corrected the
    preceding paragraph's claim that `center_on_summit` "already uses" the
    `rdf = rdf if inplace else rdf.copy()` pattern — it no longer does,
    because it no longer takes `inplace` at all — to past tense.
    Evidence: `git show b3ece21:fragmentomics_tools/geometry.py`,
    `center_on_summit` (line 171) — signature is `center_on_summit(rdf:
    "RegionDataFrame")`, no `inplace` parameter; `git show
    b3ece21:fragmentomics_tools/dataframe.py`, line 602, same. Flagged as an
    owner decision point in `OPEN.md` (item 1), not resolved by this
    reconciliation.

## Items verified but requiring no change to the document

- **F10(c) — empty-output dtype inconsistency (`object` vs `float64`).** The
  review calls this cosmetic and recommends no fix. The document does not
  discuss empty-output dtype behaviour anywhere, so there is no passage to
  correct.
- **F3 (discovery cost on plain frames) and F4-F9 (process/test-coverage
  findings).** None of these describe the *design* — F3 is a performance
  characteristic of the current discovery scan, and F4-F9 are
  implementation/test gaps. The design doc does not make a performance claim
  about discovery cost or discuss `_check_has_fragment_array`'s validation
  style, so nothing in it needed correcting for these. F3's in-flight,
  uncommitted fix is noted in `OPEN.md` because it changes a sentence this
  reconciliation just wrote (the "pays only that check" line in step 1).
- **The `all()`/`any()` aggregation for a mixed-`can_widen` column.** Verified
  at `b3ece21`: `_positional_columns` uses
  `all(bool(v.can_widen) for v in hits)` — a column with any type that
  cannot widen is treated as unable to widen as a whole. The rewritten step
  3 states this ("one type that cannot follow is enough to refuse the
  column"), matching the committed code. See `OPEN.md` item 2 for a
  discrepancy found in the *uncommitted* WIP diff, not in this committed
  behaviour.
