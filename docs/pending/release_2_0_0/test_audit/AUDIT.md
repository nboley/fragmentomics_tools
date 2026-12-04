# Test-assertion audit — fragmentomics_tools 2.0.0 (files outside Phase 4a-ii)

Worktree: `.claude/worktrees/f10-test-fix`, branch `version_2`, HEAD `748be0e`.
Auditor: test-audit agent, 2026-12-04. Read-only: no repository file changed.

## Premise

The premise is mostly correct. Most expected values come from first principles,
hand-computed coordinates or a real `bedtools` oracle. The exceptions are below.
Three of the gaps hide real wrong answers in production code. One of those is
pinned blind by a passing test.

## Evidence

- [Verified] Targeted run: `test_dataframe.py test_region.py test_interval_corner_cases.py
  fragment_array/test_load_fragment_arrays_handle_reuse.py` gave **1 failed / 236 passed**.
  The 1 failure is `test_get_one_hot_encoded_sequence`, the known missing-GRCh38 failure.
- [Verified] `tests/test_bg_e2e.py::TestPhaseARef` plus `test/test_bedtools_equivalence.py --bedtools`
  gave **44 passed in 541 s**, exit 0 (`run_equiv_bge2e.log`).
- [Verified] Probes, run against the worktree code, are in this directory:
  `probe_intervals.py`, `probe_nearest_strand.py`, `probe_direction.py`.
  The `bedtools` 2.31.1 oracle outputs are quoted inline below.

## Findings

Severity: **High** = a test is missing or wrong, and the gap hides a silent wrong answer.
**Medium** = a test does not pin the contract it claims to pin, or the harness can
silently pass. **Low** = weak, stale or coupled to implementation details.

| # | File | Test | Sev | Wrong or missing assertion | Intended behaviour (source) | Fix |
|---|---|---|---|---|---|---|
| H1 | test_interval_corner_cases.py | *missing*: `nearest(..., same_strand=True)` | **High** | No test exists anywhere. [Verified] Probe: A `chr1:1000-1100 +`, B0 `1100-1150 -`, B1 `1200-1300 +`. `nearest(a, b, same_strand=True)` returns an **empty frame**. `bedtools closest -s -d` returns B1 at distance **101**. Cause [Inferred from `intervals.py:393-432`]: bioframe picks k nearest strand-blind, and the strand filter runs afterwards and drops the row. The A row also disappears; it does not come back as a null row. | `same_strand` means "only match same-strand intervals" (`nearest` docstring; interval_api_design §bioframe mapping). An unmatched A row gives null `b_pos`/`distance` (`test_no_match_distance_null`). bedtools `-s` is the stated convention. | Add a corner test: expect `(a_pos=0, b_pos=1, distance=101)`, hand-computed (gap 100 → 101). Add a `closest -s -d` differential to the equivalence suite. The test will fail. Report it to the owner as a production defect. Do not weaken the test. |
| H2 | test_interval_corner_cases.py | `TestNearestParameters::test_direction_*` | **High** | Only `+` and `.` A rows are tested. [Verified] Probe: for a `-` strand A, `direction="upstream"` returns the **lower**-coordinate B. `bedtools closest -D a -id` returns the **higher**-coordinate B (`-201`). `nearest` is strand-blind for `direction`. `test_direction_with_strandless` asserts only `up != down`. | Cannot tell from the design. interval_api_design names `direction` but does not define it. The test docstrings imply strand-aware behaviour: "For + strand, upstream = lower coordinates"; "strand-aware direction is the area it gets wrong most often". The library elsewhere is strand-aware (D14). | Get an owner ruling: strand-aware (bedtools `-D a`) or genomic (bedtools `-D ref`). Then add a `-` strand test with a hand-derived `b_pos`. In the strandless test, assert `up.b_pos == 0` and `down.b_pos == 1`, not only that they differ. |
| H3 | test_dataframe.py | `TestBedDf::test_rdf_bed_df_columns`, `test_srdf_bed_df_columns`, `test_srdf_save_as_bed_roundtrip` | **High** | The tests assert 4 columns, including `strand`. Every fixture is strandless, so the tests cannot see the strand values. [Verified] `bed_df` selects `_critical_bed_columns = ["contig","start","stop"]` (`dataframe.py:445,943`). `RegionDataFrame.__init__` then re-adds `strand="."` (`:509-510`). A frame with strands `-`,`+` gives `bed_df.strand == [".","."]`. `save_as_bed` therefore writes `.` for every stranded region. The 4-column expectation was copied from this side effect. [Verified] `main` uses the same mechanism (`_required_columns` = the same 3 columns), so this is pre-existing, not a 2.0.0 regression. | CHANGELOG B18: the output is `contig, start, stop, strand`. A strand column that is always `.` is not a meaningful reading of that. | Add a stranded fixture and assert `list(bed.strand) == ["-", "+"]`, plus the file contents for `save_as_bed`. The test will fail. Report it. The fix (add `strand` to the selection, or a separate BED-column list) is a computed-output change and needs owner approval, as D3 did. |
| M1 | test_interval_corner_cases.py | `TestFromBedsMergedCornerCases::test_single_bed` | Medium | The docstring says "Single-file path delegates to from_bed". That is the **removed** 1.5.0 behaviour. The fixture has two non-overlapping rows, so it gives 2 rows under both the old and the new behaviour. The test does not pin B11. [Verified] Probe: one file with overlapping rows gives 1 row, columns `[contig,start,stop,strand]`. | CHANGELOG B11: a single file now merges and returns `contig, start, stop, strand="."`. | Use overlapping rows with name/score/strand. Assert 1 row, the exact column list, and `strand == "."`. Fix the docstring. |
| M2 | test_dataframe.py | `test_intersect_region_dataframe` (+ module docstring) | Medium | Each A row overlaps exactly one B row. The old pair-join and the new subset therefore both give the same 2 rows. The test checks `[0]` and `[1]` only. It does not check `len`, the columns, a dropped non-overlapping A row, an A row that overlaps two B rows, or 3-frame chaining. The module docstring still says `join_on_overlap` exists and that this test asserts through it. | CHANGELOG B17: the rows of the first frame that overlap **every** later frame, **once each**, with the **first frame's columns only**. | Add an A row that overlaps 2 B rows (expect it once), an A row that overlaps nothing (expect it dropped), a third frame, `len(...) == n`, and `list(columns) == list(rdf_1.columns)`. Rewrite the docstring. |
| M3 | test_interval_corner_cases.py | *missing*: `merge(..., same_strand=True)`, `cluster(..., same_strand=True)` | Medium | No test exists anywhere. [Verified] Probe: `merge(same_strand=True)` keeps two **overlapping** `.` rows as separate, unmerged rows. `bedtools merge -s` and `cluster -s` **drop** `.` rows entirely. `test_merge_ignores_strand` checks only `len`. It does not check the output `strand` column. | interval_api_design states the `.`-vs-`.` rule for matching operations only. For merge and cluster, the only statement is a code comment (`_cluster_df`: "every unstranded row in a cluster of its own"). CHANGELOG B3: strand is `.` unless `same_strand=True`. | Get an owner ruling on `.` rows under `merge`/`cluster(same_strand=True)`: keep each one alone, merge them, or drop them as bedtools does. Pin the ruling. Assert `merged.strand` for both `same_strand` values. |
| M4 | test_bedtools_equivalence.py | `test_intersect_u` (synthetic + real), `test_intersect_f_half` (both), `test_intersect_f_half_reciprocal`, `test_merge_d10`, `test_window_w10`, `TestRealDataSubtract`, `test_cluster_count` | Medium | These compare **counts** only. bedtools_equivalence.md claims row-set identity for `merge -d 10` ("Row sets identical") and for `-u`. The real `-f 0.5 -r` oracle is 0 = 0, so an implementation that returns nothing under `reciprocal` passes. No differential exists for `-s` (same_strand), `closest -D` (direction), `closest -k`, `-io`, or real-data `closest`. That is why H1 and H2 survived. | bedtools_equivalence.md: "the specification that test_bedtools_equivalence.py tests against"; "row sets identical (set comparison, not just count)". | Compare `(contig,start,stop[,b...])` sets as `test_intersect_wa_wb_row_set` already does. Add a reciprocal case with a non-zero oracle. Add `-s`, `-D a`, `-k 2` and `-io` differentials. Compare cluster groupings, not counts. |
| M5 | test_bedtools_equivalence.py | `real_data` / `real_bed_files` fixtures | Medium | [Verified by reading, `:164-186`] Pytest builds fixtures before the test body runs. When the data is absent, the `real_data` fixture calls `pytest.skip`, so `_require_real_data` never runs. With `--bedtools`, missing EFS data **skips** instead of failing. If bedtools is absent and the data is present, `_sort_bed` runs `None sort ...`, and the test **errors** instead of skipping. | Module docstring and Makefile: `--bedtools` "makes absent bedtools/data a failure rather than a skip". Without the flag, the tests skip. | Make the fixtures call `_require_real_data(request)` / `_require_bedtools(request)` themselves, with `request` passed as a fixture argument. |
| M6 | test_interval_corner_cases.py | *missing*: empty input | Medium | [Verified] Probe: a frame from `from_bed` on an empty BED has object-dtype columns. Then `overlaps`, `overlap_indices` and `nearest` raise bioframe's `TypeError: Invalid bedFrame`. A zero-row `.iloc[[]]` slice works for those three, but `merge`/`cluster` raise `ValueError: No objects to concatenate`. | Not stated. `TestMinDistValidation` states the principle that backend error wording must not leak through the API. An empty result after a filter is an ordinary input. | Get an owner ruling: return empty results, or raise our own error. Pin it for both empty constructions (`from_bed` on an empty file, and `.iloc[[]]`). |
| M7 | test_interval_corner_cases.py | *missing*: plain `DataFrame` argument | Low-Med | [Verified] `overlaps(rdf, pd.DataFrame(...))` raises `AttributeError: 'DataFrame' object has no attribute 'ref'` (`intervals.py:29-34`). No test covers it. | Ref rule: "a plain DataFrame carries no ref and never conflicts" (layering design; CHANGELOG B19). The intervals signatures say `RegionDataFrame`. The rule's scope over `intervals` is not stated. | Get an owner ruling: exempt (skip the check when `ref` is absent), or reject with a clear `TypeError`. Pin it. |
| L1 | test_interval_corner_cases.py, test_interval_real_data.py | module docstring; failure message | Low | Both point to a "Fixture movements" table in `docs/architecture/interval_api_design.md`. [Verified] `grep -i movement` finds only the instruction (lines 559, 561), not a table. | — | Point to the live record, or restore the table. |
| L2 | test_interval_corner_cases.py | `TestReplacementExpressions::test_overlaps_with_bed_replacement` | Low | Tests `overlaps(a, b)` only. B6's recipe is `max_counts > min_size` with `reindex(..., fill_value=0)`. `min_size` and `invert` are not covered. The `intersect_with_bed` and `overlaps_with_beds` recipes (Requirement 6) are not exercised. | interval_api_design Requirement 6; CHANGELOG B5/B6. | Add `min_size > 0` and `invert` cases, plus one `from_bed(path)` round trip. |
| L3 | test_interval_corner_cases.py | `test_how_validation`, `TestMinDistValidation`, `test_*_rejects_ref_mismatch` | Low | Assert message fragments (`"how="`, `"same reference"`, `"min_dist must be >= 0 or None"`). For `min_dist` the message is the stated contract. For the others it couples the test to the wording. | — | Keep them. Prefer the type plus a minimal stable token. |
| L4 | test_bedtools_equivalence.py | `test_closest_gap_table_differential` | Low | Iterates bedtools keys only. It does not check that our result has no extra keys. It passes vacuously if bedtools prints nothing. | — | Assert `bt_dists.keys() == our_dists.keys()` and `len(bt_dists) == len(gaps)`. |
| L5 | test_dataframe.py | `test_to_tsv` | Low | Round trip checks columns and shape, not values. | — | `pd.testing.assert_frame_equal` on the values. |
| L6 | test_dataframe.py | `test_rdfs_equal` | Low | Tests pandas `.equals`, not the library's `equals_rdf`. Same coordinates on different refs are not tested. | — | Test `equals_rdf`. Decide and pin the cross-ref answer. |
| L7 | test_dataframe.py | `test_lift_over_no_id_column` | Low | Does not assert `ref == "hg38"` after lifting. [Verified] `test_region_dataframe_ops.py:1319` covers this, so the gap is local only. | Only `lift_over` changes a ref. | Add `assert rdf_lift_over.ref == "hg38"`. |
| L8 | test_region.py | `test_region_resize_identity` | Low | Six parameter rows are commented out with no reason. [Inferred] Under D14 those flip/resize orders are not identities (hand check: `(1,6,+)` → flip, resize 2, flip, resize 5 gives `2-7`). Only `+` starting strands are used. | D14 midpoint rule. | Add the reason, or turn the six rows into explicit non-identity pins. Add `-` starts. |
| L9 | test_region.py | `test_get_subregion_from_jitter_and_strand` | Low | Even sizes only, so the strand-dependent parity branch of `get_resize_start` never runs. The expected formula is strand-blind. [Verified] The method has no production caller. | D14 parity convention. | Add an odd `output_size` with `-` strand, or delete the method (no callers). |
| L10 | test_region.py | `test_convert_region_succeeds` | Low | Compares `str()` only. The ref of the result is not checked. | Only liftover changes a ref. | Assert `.ref == "hg38"` and the coordinates. |

## Tests confirmed correct (selected)

- [Verified] `test_region.py::test_region_resize`: all 12 absolute pins follow from
  first principles. Rule: resize keeps the D14 midpoint (`start + L//2` on `+`/`.`,
  `stop - 1 - L//2` on `-`). Example: `100 → 501` on `-`, midpoint 1049 = `stop' - 1 - 250`,
  so the result is `799-1300`. The comment "not derivable" understates this. The
  convention is derivable from D14 midpoint preservation. `test_get_resize_starts_accepts_list_and_tuple`
  (`[799, 801]`) agrees with the same rule.
- [Verified] All `pad`/`min_dist` boundary tables in corner cases and equivalence
  match interval_api_design §"Required tests, at the boundary", including G=0.
- [Verified] Nearest distances (101, 1, 2, 0, 301) are hand-computed gap+1, and
  `TestClosestSynthetic` checks them against the real CLI.
- [Verified] The label/position tests (`test_entry_point_is_indifferent_to_index_labels`,
  `TestDuplicateIndexLabels`, `TestWindowedFrameOverlap`, `TestAttachBlacklistOnWindowedFrame`)
  pin the design's position-space contract with hand-built expected masks.
- [Verified] `test_interval_real_data.py` asserts a manifest captured from the code.
  The design accepts this explicitly ("a change detector, not a specification").
  Its key rows have an independent anchor: `merge ctcf 950936`, `overlap_indices 8804`
  and `anti 955789` equal the bedtools counts in bedtools_equivalence.md. `nearest`,
  `cluster` and `from_beds_merged` rows have no independent anchor.
- [Inferred] `TestPhaseARef` (bg_e2e) discriminates in both directions. A region
  built without `ref` defaults to hg38. That makes the hg19/hg19 test raise and
  the hg19/hg38 test not raise, so both tests catch the F2 bug.
- [Verified] The handle-reuse equivalence tests compare against an independent per-region
  `from_fragments_h5` reference field by field. `test_regions_are_not_vacuous`
  guards that the fixture regions carry fragments.

No in-scope test asserts a removed feature. [Verified] grep for `drop_overlapping_regions`,
`join_on_overlap`, `overlaps_rdf`, `pybedtools`, `mode=` and `inplace=` in these files
finds only section comments, docstrings and replacement-recipe test names. The single
`mode=` hit is `tempfile.NamedTemporaryFile(mode="w")` at `test_dataframe.py:266`.

## Per-file verdict

| File | Verdict | Grade |
|---|---|---|
| test/test_interval_corner_cases.py | Strong hand-derived boundary and position-space coverage. It misses `same_strand` on nearest/merge/cluster, minus-strand `direction`, the B11 single-file change and empty input. H1 and H2 hide wrong answers. | B- |
| test/test_bedtools_equivalence.py | A real independent oracle, but mostly count-only. It has no `-s`/`-D`/`-k` differentials, and its skip/fail harness has a hole (M5). | B- |
| test/test_interval_real_data.py | A sanctioned change detector, partly cross-anchored to bedtools. Stale pointer (L1). | B+ |
| test/fixtures/interval_manifest.tsv | Code-captured by design. Key rows agree with the bedtools-verified counts. | B+ |
| test/test_dataframe.py | `TestBedDf` blindly pins a strand-dropping `bed_df` (H3). B17 is not discriminated (M2). Docstring is stale. | C |
| test/test_region.py | D14 resize pins are verified from first principles. Minor gaps only. | A- |
| test/fragment_array/test_load_fragment_arrays_handle_reuse.py | Independent reference, fork guard, ref check on every attach path and per handle. | A |
| tests/test_bg_e2e.py (`TestPhaseARef`) | Discriminating in both directions. | A |

## Overall grade: **B-**

Most assertions come from first principles or a real oracle. No test asserts a removed
feature. Before tagging v2.0.0, the owner must decide on H1-H3: each is a silent wrong
answer in shipped code that the current suite cannot see. H1 and H3 need no new
design. The correct answer is already stated (bedtools `-s`; CHANGELOG B18). H2, M3,
M6 and M7 need an owner ruling first, then a pin.
