# Open items — reconciliation after 4a-ii (2026-12-04)

1. **Annotation-source `inplace=` convention (Phase 4b) has lost its only
   cited precedent.** The "Decisions" section still proposes
   `rdf = source.annotate(rdf, inplace=False)` for the not-yet-built
   Phase 4b annotation-source helpers, justified by analogy to
   `center_on_summit`'s `inplace`. 4a-ii removed `inplace` from
   `center_on_summit` and the rest of the geometry family. Nothing breaks
   today — 4b is unbuilt — but the argument for keeping `inplace=` on
   annotation sources needs to be re-made on its own terms before 4b starts,
   or the convention should be dropped from the design. Needs an owner call
   when 4b scoping begins; no action taken in this draft beyond flagging it.

2. **REJECTED by the EM, 2026-12-04.** Committed `7707da5` keeps
   `all(bool(v.can_widen) for v in hits)` in `_positional_columns`. The
   agent most likely read the tree while the fix round had mutant R3b
   (`all` -> `any`) applied in place. Original text follows.

   **Uncommitted WIP in the worktree changes a column's `can_widen`
   aggregation from `all()` to `any()`, which looks like a regression
   against the new mixed-type test it ships alongside.** `git status` in
   `version_2-4a-ii` shows uncommitted changes to `geometry.py` and
   `test/test_region_dataframe_ops.py` (not part of commit `b3ece21`, so
   not reflected in the delivered doc, which describes committed code
   only). The diff adds a `_SCALAR_KINDS` fast-path for F3 (the review's
   performance finding) — that part looks right — but it also changes
   `_positional_columns`'s per-column aggregation from
   `all(bool(v.can_widen) for v in hits)` to
   `any(bool(v.can_widen) for v in hits)`. The same diff adds
   `test_mixed_widenable_and_narrow_types_refuse`, which attaches a
   `can_widen=True` type and a `can_widen=False` type to one column and
   calls `expand_regions`, expecting `AnnotationCannotFollowError`. Tracing
   the uncommitted code by hand: with `any()`, a column holding one
   `can_widen=True` value and one `can_widen=False` value is reported as
   "can widen" overall, which would make `_apply_geometry` skip the
   refusal rather than raise it — the opposite of what the new test
   asserts. I have not run the suite against the uncommitted tree to
   confirm this fails (that would touch non-doc state, out of scope for a
   read-only reconciliation task); I have only traced the two functions by
   reading. **Recommend the owner or the implementer run the new test
   against the uncommitted diff before landing it** — if it passes despite
   my trace, my reading of `any()`/`all()` here is wrong and should be
   corrected; if it fails, this is a one-line fix (revert to `all()`) caught
   before commit. Either way, this reconciliation describes only the
   committed `all()` behaviour (`b3ece21`), which is self-consistent and
   matches every existing test.

3. **`center_regions_on_tf_motif`'s placement is still undecided.** Carried
   forward unchanged from the source document's own "Still open" section —
   not a question this reconciliation was asked to resolve, and no new
   evidence bears on it. Only its *interaction with attached arrays* was
   in scope (now fixed; see `CHANGES.md` item 11).

4. **Method-count table (61/44/41) and `drop_overlapping_regions`'s absence
   from the "Problem" section's cross-layer list.** Out of scope for this
   pass (the task names F10 and D1-D5, both about the 4a-ii section only).
   Carried forward from the prior reconciliation's `UNRESOLVED.md`, which
   flagged the same gap and made the same scope call. Still unresolved.

5. **F4 (pre-existing, not part of 4a-ii's contract): `_check_has_fragment_array`
   is a bare `assert` with a wrong method name in its message
   (`attach_fragment_array`, the real method is `attach_fragment_arrays`).**
   Verified still present at `b3ece21`
   (`fragmentomics_tools/dataframe.py:1389-1393`). The design document does
   not discuss this validation at the level of assert-vs-raise or document
   `_check_has_fragment_array` by name anywhere, so there is no passage to
   correct — consistent with the prior reconciliation's treatment of
   similar assert-based validation details. Flagging only so it is not lost:
   this is a real, independently-fixable bug (change `assert` to `raise
   ValueError` and fix the method name), separate from anything 4a-ii
   changed, and the review marked it Medium severity.
