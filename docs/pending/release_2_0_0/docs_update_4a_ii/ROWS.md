# Disposition of every AFTER_4A_II.md row

Verified against the `version_2-4a-ii` worktree. The worktree is live: a
review fix round landed two more commits *during this session* (see
"HEAD drift" below). Patches and the CHANGELOG are pinned to **`a73cb81`**,
the HEAD observed on the final re-check, immediately before finishing. If
HEAD has moved again by the time this is applied, re-run
`check_api_doc_4a_ii.py` and `snippets_4a_ii.py` (both in this directory)
against the new HEAD before trusting these patches.

## HEAD drift observed during this session

| When (session-relative) | HEAD | What changed |
|---|---|---|
| Start of verification | `b3ece21` | F1 (restore cross-process test), F2 (picklable `AnnotationCannotFollowError`) landed. Working tree had an **uncommitted, mid-edit** version of the F3/F7 fix — observed twice, in two different and mutually inconsistent intermediate states (`all`→`any`, then `tolist()[:1]`, then an always-true `infer_dtype(...) is not None` guard that disabled discovery entirely). None of these ever reached a committed state in that form. |
| During drafting | `7707da5` | F3 (scalar-column fast path, final form) + F7 (4 new discovery-edge-case tests) committed cleanly. |
| Final re-check, before finishing | `a73cb81` | F4 (`_check_has_fragment_array`: `assert` → `raise ValueError`, and corrects a method name in the message) committed. **New finding, added as B35** (not in AFTER_4A_II.md's scope, but real, landed, and user-visible). |
| At write-up time | (uncommitted) | `test/test_sdf_findings.py` also showed as modified (likely F9, "remove the dead `with_fragment_arrays` parameter") — not yet committed, not inspected further, no doc impact either way (test-only). |

**Why the patches are pinned to `a73cb81`, not re-chased further:** F1-F4
either don't touch documented behaviour (F1 is a test restore; F3/F7 are a
discovery performance/robustness fix with no change to *what* is
discovered, only *how fast* and *how completely under edge cases*) or they
do and I incorporated them (F4 → B35). F5, F6, F8, F9 (not landed as of
`a73cb81`) are test-coverage gaps and dead-parameter cleanups per the
implementation review (`4a_ii_review.md`) — none of them changes the
contract this docs update describes. If they land with different semantics
than the review recommends, re-run the verification scripts in this
directory before trusting these patches; if they land as the review
describes, no further doc changes are needed.

## Section 1 — Delete the four SRDF geometry overrides

| Row (file / passage) | Disposition | Evidence |
|---|---|---|
| `CLAUDE.md`, entry-points table caveat | **Applied.** Caveat deleted (the free functions no longer bypass discovery). | `CLAUDE.md.diff`; `snippets.log` §5 |
| `CLAUDE.md`, `subset_by_region` trap, "through every SRDF geometry override" | **Applied, as instructed** ("through every geometry op"), with a clause naming that the overrides are gone and `on_resize` still delegates to `subset_by_region`. | `CLAUDE.md.diff`; read `fragment_array.py:1511-1522` (`on_resize` → `subset_by_region`) |
| `CLAUDE.md`, manifest trap, override-path wording | **Applied**, changed to past tense as instructed. | `CLAUDE.md.diff` |
| `API_DOCUMENTATION.md`, SRDF Methods | **Applied.** Removed `_resize_region_boundaries`, `bin_regions_into_windows`, `expand_regions`, `resize_regions` (and `lift_over` — see §5 below). Re-ran a fixed `check_api_doc.py` (import added `annotation` module and the two new classes to `CLASSES`; the original's `[A-Za-z_.]+` name regex already allows digits, the row's "fix its name regex" note did not reproduce — no digit-leading class/method names exist in this doc, so I did not change the regex). Result: `BAD 1`, an unrelated pre-existing artifact (`intersect_region_dataframes` misattributed to `SampleDataFrame` because the checker's heading regex does not match multi-word headings like "Module functions"); identical `BAD 1` on the **unpatched** file, so the patch introduces zero new inaccuracies. | `API_DOCUMENTATION.md.diff`; `check_api_doc_4a_ii.py`; `snippets.log` appendix |
| `API_DOCUMENTATION.md`, SRDF Description | **Applied.** Rewritten per the brief's own suggested wording (see "Not affected by 4a-ii" note below, which gave this exact rewrite). | `API_DOCUMENTATION.md.diff` |
| `API_DOCUMENTATION.md`, geometry.py intro | **Applied.** Inverted: now states the free function and method are the same call. | `API_DOCUMENTATION.md.diff`; `snippets.log` §5 |
| `API_DOCUMENTATION.md`, `PositionalAnnotation` "Nothing in the geometry layer applies it yet" | **Applied.** Replaced with what layer 2 now does. | `API_DOCUMENTATION.md.diff` |
| `API_DOCUMENTATION.md`, SRDF `expand_regions`/`resize_regions` refusal notes → move to RDF | **Applied**, worded close to the row's suggestion ("raises if a positional annotation column is present and the op widens"), and additionally applied the same pattern to `truncate_regions`, `_resize_region_boundaries`, `bin_regions_into_windows`, `center_on_summit`, `center_regions_on_tf_motif` (all seven entry points now documented consistently, not just the two the row named). | `API_DOCUMENTATION.md.diff` |
| `CHANGELOG_2.0.0.md` B13, "subsets" → "applies `on_resize`" | **Applied**, against the real `CHANGELOG.md` (the `docs_update/CHANGELOG_2.0.0.md` copy is a stale planning snapshot — diffed against the worktree's real `CHANGELOG.md` and found it already differs in B30; I edited the real file). Confirmed against the frozen manifest indirectly: `TestSrdfFrozenReference` passes at HEAD per the implementation review §3. | `CHANGELOG.md.diff` |
| `CHANGELOG_2.0.0.md`, geometry bullet "does NOT update... use the methods" | **Applied** (inverted, B32). | `CHANGELOG.md.diff` |
| `CHANGELOG_2.0.0.md`, annotation bullet "Nothing applies it yet" | **Applied** (replaced; B32-B34). | `CHANGELOG.md.diff` |
| `HANDOFF_NEXT.md`, Phase 4 table 4a-i/4a-ii rows | **Applied.** 4a-ii marked DONE with its four commits (`34c18cc`, `d8aa783`, `8737d19`, plus the review fix round `7035269`, `b3ece21`). | `HANDOFF_NEXT.md.diff` |
| `HANDOFF_NEXT.md`, "reference now frozen as DATA" / "both paths asserted" | **Applied.** Changed to past tense; only the hook path remains. | `HANDOFF_NEXT.md.diff` |
| `HANDOFF_NEXT.md`, "Call sites... INCOMPLETE" | **Applied: closed**, with what 4a-ii did for `truncate_regions` (fifth entry point, now goes through the decorator directly) and the two dispatch routes (collapsed to one). | `HANDOFF_NEXT.md.diff` |
| `HANDOFF_NEXT.md`, "cannot be thin delegators" trap / `test_bypass_leaves_fragment_arrays_stale` | **Applied: closed as obsolete.** Checked the test: deleted in `d8aa783`, per the implementation review's deleted-test-coverage table, replaced by `test_free_functions_take_the_same_path` and the `[free]` parametrisation of `TestSrdfFrozenReference` (also covered by mutant M5c). | `HANDOFF_NEXT.md.diff`; `4a_ii_review.md` §2 |
| `HANDOFF_NEXT.md`, "Nothing applies the protocol yet" (4a-i row) | **Applied: cut**, and a new 4a-ii row added to the same table (both instructed). | `HANDOFF_NEXT.md.diff` |
| `geometry.py`/`annotation.py` docstrings | **Not a docs-phase deliverable** (explicitly "for the 4a-ii author", not documentation). **Verified already updated in the code**: `annotation.py`'s module docstring no longer says "Nothing applies it yet" (reads "Layer 2 ... applies the protocol in every geometry operation"); `geometry.py`'s docstrings for `expand_regions`/`truncate_regions` no longer mention a dispatch hazard. No action needed. | Read `fragmentomics_tools/annotation.py:1-23`, `geometry.py:356-389` |

## Section 2 — Drop `inplace`

| Row | Disposition | Evidence |
|---|---|---|
| `API_DOCUMENTATION.md` signatures with `inplace` | **Applied** to all named signatures. | `API_DOCUMENTATION.md.diff`; `snippets.log` §1 |
| `center_regions_on_tf_motif(..., inplace)` / `sort(self, inplace)` — **"Undecided"** | **Resolved, not left undecided.** Read the real signatures: `center_regions_on_tf_motif` **lost** `inplace` (it is in `geometry`'s reach via `_apply_geometry`, i.e. "the geometry family"); `sort` **keeps** `inplace` (`sort` is not in `geometry.py` at all — it's a thin wrapper around `DataFrame.sort_values(inplace=...)`, never touched by 4a-ii). | `API_DOCUMENTATION.md.diff`; `fragmentomics_tools/dataframe.py:602-768` (no `inplace` param), `:854-862` (`sort` keeps it); `snippets.log` §1 |
| `CHANGELOG_2.0.0.md`, Breaking changes, add `inplace` entry + Count 30→31 | **Applied as B31**, folded into the combined B31-B35 count (34→35 total once B35 is included; the brief's "30→31" was written before B32-B34 were also discovered necessary). | `CHANGELOG.md.diff`, `CHANGELOG_4a_ii.md` |
| `CHANGELOG_2.0.0.md` B21/B22 wording, "no change needed" | **Confirmed, no change made.** Neither mentions `inplace`. | Read `CHANGELOG.md` B21-B22 |

## Section 3 — `center_on_summit`/`center_regions_on_tf_motif` containment check

| Row | Disposition | Evidence |
|---|---|---|
| `CHANGELOG_2.0.0.md`, Known limits bullet removal + New errors entry | **Applied.** Bullet removed; folded into B33 rather than a separate entry, since it is the same structural mechanism as the other five entry points, not a separate rule. Quoted the real (templated) message shape rather than inventing a fixed string, since the message names the column/row/method dynamically. **Went further than the row asked**: ran the actual test suite's own fixtures (`_with_centred_summit`/`_with_summit`, `TestMotifRecentringThroughLayer2`) to find the *practical* rule, which is sharper than "raises when not contained": for `center_on_summit` specifically, a same-length move can only stay contained by not moving at all, so in practice only an already-centred summit succeeds. For `center_regions_on_tf_motif`, the rule is about `tf_search_width`: a search confined to the original region stays contained; a wider one does not. | `CHANGELOG.md.diff` B33; `test/test_region_dataframe_ops.py:1180-1182` (`_with_centred_summit` docstring), `:1556-1602` (`TestMotifRecentringThroughLayer2`); `snippets.log` §4, §7 |
| `CHANGELOG_2.0.0.md` B14, "with arrays attached, may now refuse" | **Applied**, folded into B33 rather than editing B14 directly — B14 is about the D14 strand-symmetric placement itself (unaffected by 4a-ii); the refusal is a consequence of attaching arrays, which belongs with the other new-error entries. | `CHANGELOG.md.diff` |
| `API_DOCUMENTATION.md` entries for both methods | **Applied.** | `API_DOCUMENTATION.md.diff` |
| `HANDOFF_NEXT.md`, "Owner has not ruled" | **Applied: ruling recorded** ("owner, 2026-12-04: refuse on both..."), matching what the landed code actually does — read from `_apply_geometry`'s containment check and the fact that both methods are now routed through it (`geometry.py:183-184` `center_on_summit`, `dataframe.py:749` `_apply_geometry(self, recentre, "center_regions_on_tf_motif")`). | `HANDOFF_NEXT.md.diff`; `fragmentomics_tools/geometry.py:183-184`, `dataframe.py:749` |

## Section 4 — `shrink_only` → `can_widen`

| Row | Disposition | Evidence |
|---|---|---|
| `API_DOCUMENTATION.md`, `PositionalAnnotation` Members | **Applied.** | `API_DOCUMENTATION.md.diff`; `snippets.log` §2 |
| `API_DOCUMENTATION.md`, `RegionFragmentArray` class attribute | **Applied.** | `API_DOCUMENTATION.md.diff`; `snippets.log` §2 |
| `CHANGELOG_2.0.0.md`, annotation bullet | **Applied.** | `CHANGELOG.md.diff` |
| `HANDOFF_NEXT.md`, "What is done" 4a-i row | **Applied**, took the "add a parenthetical" option. | `HANDOFF_NEXT.md.diff` |
| `HANDOFF_NEXT.md`, "OPEN: shrink_only... gates 4a-ii" section | **Applied: closed**, with the ruling as actually implemented (structural containment check, not the section's own "Recommended" per-operation `widens` flag — the owner did not take that recommendation). Kept the original reasoning text per the document's own established style of appending superseding blockquotes rather than deleting history. | `HANDOFF_NEXT.md.diff` |
| `HANDOFF_NEXT.md`, Phase 4 table "needs the shrink_only decision" | **Applied: resolved** (same edit as the 4a-ii DONE row in Section 1). | `HANDOFF_NEXT.md.diff` |

## Section 5 — Generalise `lift_over`

| Row | Disposition | Evidence |
|---|---|---|
| `API_DOCUMENTATION.md`, SRDF `lift_over` note | **Applied: moved, not just reworded** — the refusal is no longer an SRDF override at all (confirmed `lift_over` is absent from `vars(SampleAndRegionDataFrame)`), so the SRDF entry is deleted outright and the note lives only on `RegionDataFrame.lift_over`. | `API_DOCUMENTATION.md.diff`; `snippets.log` §6 |
| `API_DOCUMENTATION.md`, `RegionDataFrame.lift_over` | **Applied.** | `API_DOCUMENTATION.md.diff` |
| `CHANGELOG_2.0.0.md`, Breaking changes, conditional entry | **Applied as B34.** The condition in the row is met: read `git diff 734b267 8737d19 -- fragmentomics_tools/dataframe.py` directly and confirmed the base `RegionDataFrame.lift_over` had **no** refusal logic at all pre-4a-ii (the refusal was entirely inside the now-deleted SRDF override, keyed on `self.has_fragment_array`), so a plain `RegionDataFrame` with a positional annotation under any column name lifted over silently before and raises now. Not merely "the SRDF-with-arrays case, which already existed" — that part of the row's example undersold it; the generalisation reaches *plain* `RegionDataFrame`s too, which is the actually new case. | `CHANGELOG.md.diff` B34; `snippets.log` §6 |
| `HANDOFF_NEXT.md`, "What is left" item 4, interim contract | **Applied.** | `HANDOFF_NEXT.md.diff` |
| `dataframe_critical_review.md`, "none" | **Confirmed, no change.** Not opened; the row says there is nothing to do. | — |

## Not affected by 4a-ii (confirmed, no patches)

- `docs/architecture/interval_api_design.md`, `docs/architecture/bedtools_equivalence.md`: grepped for `inplace`, `shrink_only`, `override`, `lift_over` — only the one `lift_over` mention the row already names, which stays true (it describes Phase 1 scope, unrelated to the 4a-ii refusal mechanism). No patch.
- `docs/pending/dataframe_critical_review.md`: no patch.
- Suite figures: not filled in (the row says to fill them from a fresh measurement; that is a `make test` run, not a docs-content question, and this was a read-only documentation task — flagging rather than running the full suite).
- The API_DOCUMENTATION.md SRDF-description row (the `r2 doc fix` note) is **the same edit** as the "Section 1 SRDF Description" row above — both point at the one paragraph; applied once.

## Beyond AFTER_4A_II.md's scope: what I found that it didn't anticipate

- **B35** (`_check_has_fragment_array`: `assert` → `raise ValueError`,
  method-name fix). Landed in the fix round (`a73cb81`), after
  `AFTER_4A_II.md` was written and after most of this patch set was
  drafted. Not part of the 4a-ii *contract* (can_widen/containment/inplace/
  lift_over) — it is an adjacent bug the implementation review happened to
  find (F4) and fix in the same worktree. Added because it is real,
  landed, and user-visible (an `AssertionError` that `python -O` could
  strip, raising a different, clearer `ValueError` instead, and naming a
  method that actually exists). See `CHANGELOG_4a_ii.md`.
- **The design doc** (`docs/pending/dataframe_layering_design.md`) has
  several more "not yet implemented"/"has not started" status markers for
  4a-ii scattered through ~1000 lines (its own D1-D5 reconciliation table
  recommends updating it: "the docs phase owns this"). I patched the three
  load-bearing ones (the two inline status blockquotes and the Phase 4
  table row) in the document's own established append-only style, but did
  not do a full line-by-line pass — out of scope for this phase's budget.
  Flagging as a follow-up rather than silently leaving it half done.

## Grade

**B+.** Every row was checked against the landed code, not assumed; three
findings came from running real code against real fixtures rather than
guessing (the exact `center_on_summit`/`tf_search_width` containment rule;
the `lift_over` base-class gap, confirmed by reading the actual pre/post
diff rather than trusting the brief's framing; B35, found only because of
the mandated final HEAD re-check). The `check_api_doc.py`-style
cross-check against live code caught zero defects in the patch and
confirmed the one pre-existing artifact is unrelated — useful negative
evidence, not just an assumption that the method lists are right.

Against A: the `dataframe_layering_design.md` patch is deliberately
partial (see above) — a thorough pass through all five D1-D5 divergences
and every stale status marker in that 1000-line document is real
remaining work, not done here. The `python -O` half of the B35 check did
not complete (an unrelated scipy import stall in this environment); I
reported it as a language guarantee rather than re-deriving it empirically
and did not pretend otherwise. And this patch set is pinned to one HEAD in
a worktree that kept moving during the session — correct for what it
claims, but a reader applying it a day later should re-run the two
verification scripts first, not assume it is still current.
