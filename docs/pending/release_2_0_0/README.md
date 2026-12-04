# 2.0.0 release working drafts

Drafts and plans for the 2.0.0 release. None of these is accepted yet.
Delete each one when it is applied or rejected.

- `AFTER_4A_II.md` — doc statements to change now that Phase 4a-ii has landed.
- `design_reconciliation_4a_ii/` — proposed update to
  `../dataframe_layering_design.md` for 4a-ii. Apply with
  `git apply docs/pending/release_2_0_0/design_reconciliation_4a_ii/reconciliation.diff`.
  Written against `b3ece21`; needs a pass against the final 4a-ii HEAD.
- `docs_update_4a_ii/` — patches for `CLAUDE.md`, `API_DOCUMENTATION.md`,
  `CHANGELOG.md` (new entries B31-B35), `docs/pending/HANDOFF_NEXT.md` and the
  design doc, verified against `version_2-4a-ii` at `a73cb81`; `ROWS.md` gives
  the disposition of every `AFTER_4A_II.md` row. Its
  `dataframe_layering_design.md.diff` touches 3 spots and overlaps
  `design_reconciliation_4a_ii/reconciliation.diff` at the hunk near line 844.
  Apply the reconciliation diff first, then carry these 3 spots over by hand.
- `impact_4a_ii/` — external-caller impact of Phase 4a-ii across
  fragmentomics_tools, biomarker and biomarker-projects: zero live `.py` or
  notebook callers break or change. Scanner scripts included; the raw hit
  dumps (1.4 MB) stay in `/efs/analytics/nathanboley/em_evidence/version_2/prerelease/after_4a_ii/`.
- `simplify/` — the simplification plan (`PLAN.md`, grade B+) and its LOC
  projection: 3,652 -> 3,359 code lines on `fa5b450` with no behaviour change
  (target 3,431), plus the replayable edit scripts (`proto_edits/`, `replay.py`)
  and caller counts. Public-API removals in `PLAN.md` §5 await the owner. Each
  edit script asserts its exact preimage, so it fails loudly on a moved base.
- `mutants_all/` — one runner (`run_all.py`) for every review mutant harness,
  run against a `git archive` export, never a worktree. The validation run at
  `b3ece21` was still in progress when committed; results land in
  `/efs/analytics/nathanboley/em_evidence/version_2/mutants_all/`. R1, R3b and
  R7 survive at `b3ece21` as expected: the tests that kill them landed later
  (`7707da5`, `fa5b450`).
- `test_audit_4a_ii/` — test audit of the six 4a-ii test files (A-), with its
  monkeypatch mutants.
- `test_audit/` — test audit of the release test files 4a-ii does not touch
  (grade B-), with its probe scripts. Run a probe with `PYTHONPATH` set to the
  repo root.
- `reviews/` — implementation-review reports for the release branches:
  4a-ii round 1 (B+), intervals fix A (A-), test-audit fixes M1/M2/M5 (B+;
  its F1-F4 fixed in `6f2ceb2`), bed-strand H3 + L5-L10 (A-),
  intervals fix B (B+), 4a-ii round 2 (A-), BED6 round 2 (B+), intervals
  combined (B+; branch's own diff A-), API branch Group A/B/C + fold (B+).
