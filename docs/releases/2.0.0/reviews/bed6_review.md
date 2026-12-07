# Review round 2: `version_2-bed-strand` (`ade2469..0c5149a`)

**Grade: B+.** The BED6 change is correct for every ordinary frame. One
regression blocks A-: `bed_df` now raises `KeyError` on a frame whose
`strand` column was deleted in place. At `ade2469` that frame wrote `.`.
The fix is about 2 lines plus one test. With M1 fixed, the grade is A-.
No finding is Critical or High.

Runs: `git archive 0c5149a` in `src/`. Env `biomarker_env`, with its `bin/` on
`PATH`, `pytest -p no:cacheprovider`. Nothing was run in the worktree.
I made no edits.

## Findings

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| M1 | Medium | fragmentomics_tools/dataframe.py:952 | Regression. `strand = self["strand"]` reads the source frame. After `del rdf["strand"]`, `bed_df` and `save_as_bed` raise `KeyError: 'strand'`. At `ade2469` the code read the strand from the reconstructed copy, which re-adds `strand="."`, so this frame wrote `.`. The code comment, B18 and `API_DOCUMENTATION.md:209` all say "a missing strand is `.`". `test_rdf_bed_df_no_strand_column_is_dot` does not cover this path: it builds the frame without `strand`, and `__init__` adds the column. Round-1 L4 asked for a `del rdf["strand"]` test. | [Verified] `probe.log` case `del_strand`: `RAISED: KeyError: 'strand'`. [Verified] round 1 `bed_strand_review/del_probe.log`: `ade2469` gave `.`. [Verified] `drop(columns="strand")` still gives `.` (`probe.log` case `drop_strand`), because `drop` re-runs `__init__`. | `strand = self["strand"] if "strand" in self.columns else pd.Series(".", index=self.index)`. Add a test: build the stranded RDF, `del rdf["strand"]`, expect `bed_df["strand"] == [".", ".", "."]`. |
| M2 | Medium | fragmentomics_tools/dataframe.py:950-951 | A NaN in an existing `name` or `score` column is written as an empty field. An integer `score` column that holds a NaN becomes float and writes `10.0`. A float `score` writes `1.5` and `2.0`. Strand NaN maps to `.`, so the rule is not the same for the three columns. UCSC `bedToBigBed` rejects all three files. bedtools accepts them. The owner ruling covers absent columns only, so the NaN and float behaviour is undecided. | [Verified] `probe.log`: `nan_name` gives `chr1\t300\t400\t\t0\t+`; `int_score_with_nan` gives `10.0`, an empty field, `30.0`; `float_score` gives `1.5`, `2.0`, `3.0`. [Verified] `bedtobigbed.log`: "Expecting 6 words … got 5" (empty name), and "Trailing characters parsing signed integer in field 5 … got 1.5" (float score). [Verified] `bedtools sort` and `intersect -s` accept the same files (`probe.log` case `bedtools_empty_fields`). | Owner decides. Proposed: fill a NaN `name` with `.` and a NaN `score` with `0`, the same as strand. Leave a non-integer score as is, and state in B18 that `score` is written unchanged (UCSC tools need an integer). Rounding or casting the score changes output values, so it needs owner approval. |
| L1 | Low | test/test_dataframe.py:285-415 | No test covers a repeated or non-default index. The code comment at `dataframe.py:948-949` names this case ("an index with repeated labels … must not realign"), but no test fails if someone changes the positional `.to_numpy()` assignment to label alignment. | [Verified] `probe.log` cases `dup_index` (index `[0,0,1]`) and `nondefault_index_order` (index `[5,3,9]`): the rows come out correct today. [Verified] `grep` of `TestBedDf`: no test sets `.index`. | Add one test: index `[0, 0, 1]`, `name` `a,b,c`, `score` `1,2,3`. Expect `[["chr1",100,200,"a",1,"-"], ["chr1",300,400,"b",2,"+"], ["chr2",500,600,"c",3,"."]]`. |
| L2 | Low | docs/pending/dataframe_layering_design.md:131; docs/pending/HANDOFF_NEXT.md:82 | Both say SRDF output went "6 columns → 4". The output is now 6 columns, in BED6 order, without `sample_id` and `frag_h5`. | [Verified] `grep` on the export. | Change to "SRDF writes BED6 without `sample_id` / `frag_h5` (CHANGELOG B18)", or delete the parenthetical. |
| I1 | Info | fragmentomics_tools/dataframe.py:451,501 | This predates the change and is out of scope. `_optional_bed_columns` is `["id", "score", "strand"]`, but BED column 4 is `name`, and `bed_df` uses `name`. `RegionDataFrame(pd.DataFrame(), ref=…)` builds 9 columns with `contig,start,stop` repeated. `bed_df` on that frame returns 9 columns, but it has 0 rows, so the file is empty. | [Verified] `probe_empty_noncols.log`. | No action for 2.0.0. Record it in deferred work if wanted. |

## Checks the task asked for

| check | result |
|---|---|
| BED6 column order | [Verified] `contig,start,stop,name,score,strand` for RDF and SRDF (`probe.log` cases `default`, `srdf`). |
| Types | [Verified] default dtypes: `start`/`stop`/`score` `int64`, `name`/`strand` object (`probe.log` case `default`). |
| name/score precedence | [Verified] frame columns win when present (test `test_rdf_bed_df_own_name_and_score`, passes). A frame `id` column is not used as `name` (`probe.log` case `extra_cols_and_id`). |
| NaN / `pd.NA` / None strand | [Verified] each becomes `.` (`test_rdf_bed_df_nan_strand_is_dot`; `probe.log` case `default`). A deleted column raises: M1. |
| Repeated index | [Verified] correct, no test: L1. |
| SRDF column dropping | [Verified] `sample_id`, `frag_h5` and `extra` are dropped (`probe.log` case `srdf`). |
| Extra columns | [Verified] dropped (`probe.log` case `extra_cols_and_id`). |
| Source frame unchanged | [Verified] `rdf.equals(before)` is True, and the columns are unchanged (`probe.log` case `no_mutation`). |
| `from_bed` round trip | [Verified] stranded RDF → file → `from_bed` gives the same coordinates and strand, with `name="."` and `score=0`. A second save is byte-identical (`probe.log` case `roundtrip_default`). |
| bedtools reads strand | [Verified] `intersect -s` against a `+` query keeps only `chr1:300-400 +`, and `-S` keeps only `chr1:100-200 -`. `sort` orders the rows correctly (`probe.log` case `bedtools_sort_intersect`). |
| Float score | [Verified] writes `1.5` / `2.0`. bedtools accepts it, and bedToBigBed rejects it: M2. |
| No header | [Verified] the first line is data (`probe.log`; `test_srdf_save_as_bed_text`). |
| Empty frame | [Verified] 6 columns, 0 rows, empty file (`probe.log` cases `empty`, `empty_from_bed`). |
| Targeted tests | [Verified] `targeted.log`: `test_dataframe.py` + `test_region.py` give 1 failed / 73 passed. The failure is `test_get_one_hot_encoded_sequence` (missing GRCh38, known baseline). |
| Red on old code | [Verified] `bed6/red_on_95350e5.txt`: 9 failed / 2 passed. The 2 passes are the NaN-strand test and `test_rdf_bed_df_values`, which also passed on old code (round-1 `probe.log` case 5). |
| Full suite | [Verified] `bed6/make_test.log`: 2 failed / 1732 passed / 3 skipped = 1737. The 2 failures are the known missing-data pair. [Inferred] Expected total: 1718 + 12 (round 1) + 2 (`95350e5`) + 5 (`14aecb9`) = 1737. It matches. |

## Expected values, hand-derived

- `test_srdf_save_as_bed_text`: fixture rows `chr1:100-200 -`, `chr2:300-400 +`, no
  `name` or `score` → `.` and `0` → `chr1\t100\t200\t.\t0\t-\nchr2\t300\t400\t.\t0\t+\n`. Matches.
- `test_bedtools_reads_strand`: `a` = `chr1:100-200 -`, `chr1:300-400 +`, `chr2:500-600 .`.
  The query is `chr1:0-1000 -`. Both chr1 rows overlap it. `-s` keeps the same strand → only the `-` row.
  `chr2` has no overlap. Expected `chr1\t100\t200\t.\t0\t-\n`. Matches.
- `test_rdf_bed_df_no_strand_column_is_dot`: `__init__` adds `strand="."` → three
  rows `.\t0\t.`. Matches. This test does not cover the `del` path (M1).
- `test_srdf_save_as_bed_from_bed_roundtrip_name_score`: 6 fields → `Bed6Record`
  names (`formats.py:387-394`, `506-507`). `chrom` is renamed to `contig` (`dataframe.py:556`).
  `name` `p,q`, `score` `5,6`, `strand` `-,+`. Matches. Note: `[5, 6] == [5.0, 6.0]`
  in Python, so the test does not pin the score dtype. The probe shows `int64`.

## Round-1 re-check

| id | status | evidence |
|---|---|---|
| M1 (B18 header SRDF-only) | Closed | [Verified] `CHANGELOG.md:221-222`: "write BED6 for `RegionDataFrame` and `SampleAndRegionDataFrame`". |
| M2 (column 4 read as `name`) | Closed by the design change | [Verified] The strand is now column 6. The `from_bed` round trip and `bedtools -s` both read it (`probe.log`). B18 states the consequence for 4-column readers (`CHANGELOG.md:232-235`). |
| L1 (B18 tag, hash, narration) | Closed | [Verified] Each bullet carries `(14aecb9)` or `(12a76db, 14aecb9)` plus `[Verified]`. `12a76db` exists ("Drop required-column validation from DataFrameBase hierarchy"). No mechanism or process narration remains. |
| L2 (audit IDs in tests) | Closed | [Verified] `grep -i "audit [A-Z][0-9]\|(audit\|test audit"` over `test/ tests/ fragmentomics_tools/ CHANGELOG.md API_DOCUMENTATION.md` gives no hits. |
| L3 (D14 comment too broad) | Closed | [Verified] The 8 comments now read "A parity-changing resize on each strand is not an identity under D14". |
| L4 (no missing / NaN strand test) | Partly closed | [Verified] The NaN/`pd.NA` test was added. The "no strand" test builds the frame without the column, so it does not exercise `del rdf["strand"]`. That path has now regressed: M1. |

## Caller impact (`bed_df` / `save_as_bed`)

No written impact statement from the agent is in `bed6/`. `progress.md` says only
"step4: caller survey done", and the commit messages list no callers. The
survey below is mine.

fragmentomics_tools at `0c5149a` (`grep -rn` on the export, `.py`, `.md`, `.ipynb`):

| caller | effect |
|---|---|
| `dataframe.py:959` `save_as_bed` | Writes BED6 (the change itself). |
| `test/test_dataframe.py` `TestBedDf` | Updated. |
| Library code, `scripts/`, `background_model/`, `tests/` | No callers. [Verified] |
| `API_DOCUMENTATION.md:208-209,251-252` | Current. [Verified] |
| `docs/pending/dataframe_layering_design.md:131`, `HANDOFF_NEXT.md:82` | Stale "6 → 4": L2. |
| `docs/pending/release_2_0_0/test_audit/AUDIT.md:34,93` | Audit record of H3. It describes the old 4-column state as a finding, so it is history, not a claim about current output. |

/home/nathanboley/src/biomarker-projects (`rg`, `.py` + `.ipynb`, `.claude/worktrees` excluded):

| caller | effect |
|---|---|
| `projects/lupus/notebooks/fragmentomics/zdna_analysis.ipynb:10248,10252` | See below. |
| `projects/lupus/notebooks/fragmentomics/fragment_length_comparison.ipynb:5470,5474` | See below. |
| `projects/lupus/notebooks/fragmentomics/ultima_vs_illumina_flcomp.ipynb:4652,4656` | See below. |
| `projects/mgh/fragment_length_comparison.ipynb:639,643` | See below. |
| `projects/second_transplant/zdna_analysis.ipynb:10182,10186` | See below. |
| `projects/ibd_consolidated/functional_elements/abc_enhancers/abc_enhancers.ipynb:41-42` (markdown), `:74,84` | Same pattern. |
| `tf_binding_site_classification/projects/ibd/notebooks/IBD_processing.ipynb:2774` | Not a caller: `dir()` output. |

Every real caller is `load_abc_rdf(path).query(...).bed_df.drop_duplicates().assign(...)`.
[Verified] `catlas.py:504-523`: the ABC frame has no `name` or `score` column
(`ABC_score` is a different name), and its strand is forced to `.`. So
`drop_duplicates()` keys on the coordinates plus the constant `.`, `0`, `.`, and the row
count does not change. The only visible change is two extra constant columns,
`name="."` and `score=0`. In the mgh notebook the frame goes into `pd.concat` with
TSS frames (`fragment_length_comparison.ipynb` cell 15). [Unverified] Whether
those TSS frames carry `name` or `score` columns. `fragmentomics.data.load_tss_rdf`
is not in this checkout. [Verified] The notebooks import from
`/home/nboley/...`, which does not exist (`ls`), so they do not run as written.
No caller in either repo calls `save_as_bed`. Conclusion: no consumer
breaks. The one visible difference is the two extra constant columns. I
could not compare this with the agent's statement because I did not find
that statement.

## Files

`probe.py`, `probe.log`, `probe_out/`, `bedtobigbed.log`, `probe_empty_noncols.log`, `targeted.log`.
