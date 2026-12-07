# 2.0.0 — how the release was checked

What survives here is the evidence trail for 2.0.0, plus the one plan that
outlives it. The drafts that were applied (the doc patches and the design-doc
reconciliation) are gone: the documents they changed now carry their content,
so keeping the patches would leave two statements of the same thing, free to
drift.

- `reviews/` — the implementation reviews, with their grades: 4a-ii round 1
  (B+) and round 2 (A-), intervals fix A (A-), fix B (B+) and the combined
  branch (B+, A- for the branch's own diff), bed-strand (A-) and its BED6
  round 2 (B+), the test-audit fixes (B+), the API branch (B+). Each names the
  commits it reviewed and the evidence it ran.
- `test_audit/` — audit of the test files 4a-ii did not touch (B-), with the
  probe scripts. Run a probe with `PYTHONPATH` set to the repo root.
- `test_audit_4a_ii/` — audit of the six test files 4a-ii changed (A-), with
  the monkeypatch mutants it used. Four of those mutants survived the audit and
  are killed by the tests added afterwards.
- `impact_4a_ii/` — the external-caller scan, with its scanner scripts. No live
  `.py` or notebook caller breaks or changes on account of 4a-ii. The raw hit
  dumps are too large to commit and stay on EFS.
- `simplify/` — **not applied in 2.0.0.** The plan to bring the library back
  under `main`'s line count (3,652 -> 3,359 across the seven files, no
  behaviour change) with replayable edit scripts and caller counts. It is
  deferred to 2.0.1. Each edit script asserts its exact preimage, so it fails
  loudly rather than misapplying against the code as it is now, which has moved
  well past the base it was written for. Re-base before using it.

The mutant runner these reviews used is a live tool, not evidence, so it lives
in `scripts/review_mutants/`.
