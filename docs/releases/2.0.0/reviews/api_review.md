# Review: `version_2-api`, `40a5383..adf7913`

Commits: `55a2f04`, `d6041e5`, `ae16168`, `7fd847c`, `26d42e5`, `adf7913`.
Read with `git show adf7913:` / `git diff 40a5383 adf7913`. Run on `git archive`
exports in `src_old/` (40a5383) and `src_new/` (adf7913) in this directory.

## Grade: B+ (bar A-)

The code is correct. The docs are not yet consistent with it. No Critical or
High findings. Four Medium findings, all small edits. With M1-M4 fixed, the
branch is A-.

## What was checked, and the result

| Check | Result | Evidence |
|---|---|---|
| Fold: `get_sequence(one_hot=)` / `attach_sequence(one_hot=)` vs old methods | [Verified] Identical. 30 random regions, strands `+ - None .`, rc on/off, pad (0,0)/(3,5): values, Series names, attached columns, dtype `int8`, and the bytes-rc `NotImplementedError` all match. | `seq_dump.py`, `seq_old.pkl` vs `seq_new.pkl`: "diffs []" |
| `get_pfm` by hand | [Verified] Counts from plain strings (independent of the one-hot code) match `pfm.freqs.sum(0)` for rc=True and rc=False, with an `N` base and a minus strand. `pwm == counts/5`. Default is rc=True. | `pfm_hand.py`, `pfm_hand.log` |
| Simulator `attach_sequence` callers | [Verified] `measure.py:705` passes keywords only; `tests/test_simulator_measure.py` + `tests/test_simulator_draw.py` pass. | `pytest_targeted.log`: 1 failed / 231 passed (the failure is the known missing-GRCh38 `test_get_one_hot_encoded_sequence`) |
| Removed names in this repo | [Verified] No live code reference. Hits remain only in docs (M2, M3, L4, L5). | `git grep -w` loop over all removed names at `adf7913` |
| Removed names in `biomarker-projects` `.py` | [Verified] None (excluding `.claude/worktrees`). Notebook hits are all in `archive/` and use 1-arg / keyword calls. | grep at `5c9237c1` |
| Imports made unused by the removals | [Verified] None. pyflakes over the 10 touched files: old 40 lines, new 39; the only change is the undefined `SeqToEndpointsMultiResModel` gone. Pre-existing unused imports remain (L6). | `pyflakes_old.txt`, `pyflakes_new.txt` |
| Nothing outside the owner lists removed | [Verified] Every deleted symbol in the diff is on PLAN.md §5 Group A, the Group B list, or the fold. KEEP items present: `equals_rdf`, `filter_outlier_counts`, `get_sample_count_bounds`, `intersect_region_dataframes`, `str_concat_columns`, `get_fasta_path`. | diff read; `git grep "def ..."` |
| Group C | [Verified] Four `check_*` renamed `_check_*`; all 6 call sites updated; API doc entries removed. | diff |
| CHANGELOG B31-B44 snippets | [Verified] Ran each against the old method. Equal: B33 (split_on_query, from_fname/from_bed, from_random_regions shape), B35 (fragment_matrix, split_into_2 with same seed), B39 intersects, B40 (to_tsv bytes, split, iter_region_row minus strand), B41, B42 (sampled_to_frac frac<1, same seed), B44 (subregion, liftover). B32/B38 run. **B39 BED-line migration is wrong (M1).** | `changelog_snippets.py`, `snippets_compare.txt` |

## Findings

| ID | Severity | File | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| M1 | Medium | `CHANGELOG.md` B39 (≈line 397) | The migration for `to_bed3_line` / `to_bed6_line` (`from_regions(...).save_as_bed(path)`) is not equivalent. `save_as_bed` writes 4 columns, not 3. At `adf7913` it writes strand `.` for every row, so `to_bed6_line`'s `+`/`-` is lost. After `eaabda7` (branch `version_2-bed-strand`, not an ancestor) the strand lands in BED column 4 (`name`), so it is still not BED6. | [Verified] `snippets_compare.txt`: old bed6 `chr1\t10\t20\t.\t1000\t+`, new `chr1\t10\t20\t.`; `bed_df` = `copy()[["contig","start","stop"]]` re-adds `strand="."` (`dataframe.py:924`). | Give pandas one-liners: BED3 `rdf[["contig","start","stop"]].to_csv(path, sep="\t", header=False, index=False)`; BED6 `rdf.assign(name=".", score=1000, strand=rdf.strand.fillna("."))[["contig","start","stop","name","score","strand"]].to_csv(...)`. Then run it. |
| M2 | Medium | `API_DOCUMENTATION.md:183-184, 213-214` | `_get_seq` is still listed; it no longer exists. `get_sequence` is still described as "One bytes sequence per region", but it now returns one-hot arrays with `one_hot=True`. | [Verified] `git show adf7913:API_DOCUMENTATION.md`; `dataframe.py:1048-1102` | Delete the `_get_seq` entry. Use the new docstring's first line ("One sequence per region, optionally with flanking context.") and the new `get_pfm` summary line. |
| M3 | Medium | `CLAUDE.md:28, 44-45, 161-162` | The "Known traps" entry "`RegionFragmentArray.from_fname` is broken" describes a removed method. Lines 44-45 say "the 3 skips are Region doctests needing the optional `fbio`"; those doctests were removed (skips 3→0, agent-reported 1734 / 0 skipped at `26d42e5`). Every agent reads this file. | [Verified] `git show adf7913:CLAUDE.md` | Delete the `from_fname` trap. Update the baseline line and drop the "3 skips" sentence. |
| M4 | Medium | `test/test_dataframe.py` (`TestSequence.test_attach_sequence_skips_existing_column_unless_rebuild`); `dataframe.py:1104-1108` | The test drops the `sequence` column before it calls `rebuild=True`, so it never exercises `rebuild`. With the column present, `attach_sequence(..., rebuild=True)` raises `ValueError: columns overlap but no suffix specified`. `rebuild=True` therefore never works. The fold kept this pre-existing defect, and the new test makes it look covered. | [Verified] `rebuild_probe.log`: raises on both `40a5383` and `adf7913` | Production: `return self.drop(columns=name, errors="ignore").join(...)`. Test: call `rebuild=True` on the frame that still has the column and assert the bytes replace `x,y,z`. |
| L1 | Low | `CHANGELOG.md` B34-B39, B42-B44 | The file header says "Every entry carries an evidence tag". These entries rely on a section-level `[Verified: git grep ...]` that covers the caller search, not the migration snippets. | [Verified] diff of CHANGELOG | Add `[Verified: changelog_snippets.py]` to the entries whose snippet was run (all except B36/B37/B43, which have no snippet). |
| L2 | Low | `dataframe.py:1051` | `one_hot` is inserted as the 2nd positional parameter. Old `get_sequence(fa, False, 0, 5)` (rc, left, right) now means one_hot=False, rc=0, left_pad=5, right_pad=0: the padding is silently wrong. No known caller passes these positionally. | [Verified] signature diff; callers all keyword (`measure.py:705`, archive notebooks) | Make everything after `fasta_path` keyword-only (`def get_sequence(self, fasta_path, *, one_hot=False, ...)`), same for `get_pfm`. |
| L3 | Low | `CHANGELOG.md` B35 | `split_into_2_nonoverlapping_fas` defaulted `sample_size=None` to `n_fragments // 2`. The replacement snippet needs an explicit size and does not say what the old default was. | [Verified] old source, `fragment_array.py` at `40a5383` | Add "(the old default was `fa.n_fragments // 2`)". |
| L4 | Low | `docs/pending/release_2_0_0/mutants_all/run_all.py:214` | Mutant `M13_iter_region_row_drops_ref` now has no anchor (count 0). This branch made it dead; M1/M2/M3/M11 were already dead before. | [Verified] `mutant_anchors.log` | Delete M13, or mark the harness historical. |
| L5 | Low | `docs/pending/dataframe_layering_design.md:47,174,471,656,785,1022,1036`; `docs/pending/HANDOFF_NEXT.md:89,221,227`; `docs/pending/correction_outputs_design.md:144-148,911`; `docs/pending/data_plumbing_design.md:137`; `CODE_REVIEW.md` | Design and handoff docs still name `iter_region_row`, `attach_one_hot_encoded_sequence`, `check_nonneg_resize_amounts`/`check_truncation_fits`, `from_fname`, `DEFAULT_*_SCALING_FACTOR`, `to_tsv`, `oversampled`. These are historical documents, so they are not wrong as history, but `HANDOFF_NEXT.md` reads as current. | [Verified] `git grep -nw` at `adf7913` | Update `HANDOFF_NEXT.md`; leave the rest or add a one-line "names as of 1.5.0" note. |
| L6 | Low | `region.py` (`os`, `Sequence`, `Union`, `get_reference_path`), `dataframe.py` (13 names), `fragment_array.py` (`functools`, `scipy`, `reverse_sum_pool`) | Unused imports remain. All pre-date this branch, so they are out of the stated scope, but "smaller" is the release goal. | [Verified] `pyflakes_new.txt` | Optional follow-up commit. |
| L7 | Low | `dataframe.py:1126-1129` | `get_pfm` warns "does not seem to have strand information" whenever the strand set is not exactly `{"-","+"}`, so an all-plus stranded frame warns. Pre-existing. `verbose=True` default differs from `get_sequence`'s `False`. | [Verified] source | Warn only when no row has `+`/`-`. Optional. |

## Not in scope

Commits after `adf7913` (D1/D2/D4/D7/D9) were not read. Full `make test` was not
re-run; the targeted run covers the touched modules, their doctests and the
simulator `attach_sequence` users.

## Files in this directory

`seq_dump.py`, `seq_old.pkl`, `seq_new.pkl`, `pfm_hand.py`, `pfm_hand.log`,
`changelog_snippets.py`, `snip_old.pkl`, `snip_new.pkl`, `snippets_compare.txt`,
`rebuild_probe.log`, `mutant_anchors.py`, `mutant_anchors.log`,
`pyflakes_old.txt`, `pyflakes_new.txt`, `pytest_targeted.log`, `src_old/`, `src_new/`.
