# Alignment check — reconciliation.diff vs. 2.0.0 requirements (2026-12-04)

Premise is correct: the draft is scoped as a reconciliation of an existing
design doc against committed code (`b3ece21`), not new design work, which is
consistent with "clean break, no scope increase."

1. **Moves the doc toward as-built, without adding scope — yes.** [Verified,
   CHANGES.md rows 1-12] Every row rewrites a passage to match code already
   committed at `b3ece21` (dropped `inplace`, `can_widen` replacing
   `shrink_only`, deleted SRDF overrides, generalized `lift_over`,
   seven-entry-point containment check). No row proposes new behavior; row 12
   explicitly defers the one open question (annotation-source `inplace=`
   precedent) to `OPEN.md` rather than deciding it here. This is reconciliation,
   not design.

2. **Net prose/history narration — removed, not added.** [Verified, diff line
   counts via `grep -c '^\+'` / `'^-'`, headers excluded] **330 lines removed,
   174 added, net -156 lines.** The removed material is exactly the kind the
   task flags: stacked dated boxes (`OPEN at the time... RESOLVED by owner
   ruling...`, `SUPERSEDED, 2026-12-01`, `SCOPE REDUCED`, `Partially
   superseded`), a "Contract APPROVED... not yet implemented" box, and a
   "protocol EXISTS; nothing applies it yet" box — all describing how the
   design arrived, not what it is. These collapse into single present-tense
   paragraphs (e.g., CHANGES.md row 6, row 9, row 11).

3. **Over-complicated or off-goal passages — one.** The rewritten
   `## SampleAndRegionDataFrame — the hardest problem` section (diff lines
   ~242-273, "Seven entry points run through this mechanism" paragraph) keeps
   mechanism detail — naming `_shift_boundaries`, `iter_regions` vs.
   `iter_region_row`, and the `mode="exact"` overhang measurement — that reads
   as implementation narration rather than design description. It is accurate
   [Verified against CHANGES.md row 6's code citations] but is the one place
   the draft arguably under-cuts rather than over-cuts; worth a second pass to
   ask whether the `mode="exact"` history paragraph (diff lines 248-257) should
   move to a changelog instead of staying in the design doc, since it argues
   for a past rejected approach rather than describing the current one.
   Everything else reviewed is at the right altitude for a design doc.
