# 2.0.0 release working drafts

Drafts and plans for the 2.0.0 release. None of these is accepted yet.
Delete each one when it is applied or rejected.

- `AFTER_4A_II.md` — doc statements to change now that Phase 4a-ii has landed.
- `design_reconciliation_4a_ii/` — proposed update to
  `../dataframe_layering_design.md` for 4a-ii. Apply with
  `git apply docs/pending/release_2_0_0/design_reconciliation_4a_ii/reconciliation.diff`.
  Written against `b3ece21`; needs a pass against the final 4a-ii HEAD.
- `test_audit/` — test audit of the release test files 4a-ii does not touch
  (grade B-), with its probe scripts. Run a probe with `PYTHONPATH` set to the
  repo root.
