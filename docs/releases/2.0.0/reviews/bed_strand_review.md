# Review: `version_2-bed-strand` (`02350b2..ade2469`)

**Grade: A-.** The H3 code fix is correct, and the H3 tests fail on `02350b2`.
No finding is Critical or High. Two Medium findings concern the CHANGELOG
only: the B18 header and the unstated read-back consequence.
The full-suite figure after the change is not yet measured.

Runs: `git archive` trees under this directory (`02350b2/`, `ade2469/`, `red/`
= `02350b2` code + `ade2469` tests). Env `biomarker_env`, `pytest -p no:cacheprovider`.
Nothing was run in the worktree.

## Findings

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| M1 | Medium | CHANGELOG.md:221-222 | The B18 header still says "on a `SampleAndRegionDataFrame` write 4 columns, not 6". `RegionDataFrame` output now also changes: real strands replace `.`. A reader who scans headers and has an RDF skips the entry. | [Verified] `probe.log`: RDF `save_as_bed` text is `chr1\t100\t200\t.` on `02350b2`, and `chr1\t100\t200\t-` on `ade2469`. | Retitle: "**B18. `bed_df` / `save_as_bed` write `contig`, `start`, `stop` and each row's strand.**" Keep the SRDF 6→4 bullet under it. |
| M2 | Medium | CHANGELOG.md:226-232 | B18 has a consequence that the entry does not state. The 4-column file is BED4, so column 4 is `name`. The library's own `from_bed` reads it as `Bed4Record`. The strand goes into `name`, and `strand` comes back as `.`. bedtools and the UCSC tools also read column 4 as `name`, so strand-aware ops (`-s`) see no strand. Before H3 this lost only `.`. Now it loses real data. This flags the consequence. It does not re-decide B18. | [Verified] `probe.log` case 8, `ade2469`: `from_bed(save_as_bed(rdf))` gives columns `contig,start,stop,name,strand`, `name=['-','+','.']`, `strand=['.','.','.']`. [Verified] `formats.py:499-503` maps 4 fields to `Bed4Record` (`name`). | Add one bullet to B18: "The file is not BED6. A BED reader, including `RegionDataFrame.from_bed`, reads column 4 as `name` and loses the strand." Owner decides if a test should pin this. |
| L1 | Low | CHANGELOG.md:226-232 | The new bullet has no evidence tag and no commit hash; every other entry has both. It narrates mechanism ("`bed_df` selected only … the constructor re-added `strand="."`") and process ("test audit H3"). | [Verified] diff `eaabda7`; file header line 10: "Every entry carries an evidence tag". | Replace with: "The `strand` field carries each row's strand for RDF and SRDF; a missing strand is written as `.`. On `main` every row was written as `.`. Rows that differ only in strand are now distinct under `bed_df.drop_duplicates()`. (`eaabda7`) [Verified]" |
| L2 | Low | test/test_dataframe.py:150,282; test/test_region.py:215,425,356 | Test comments and docstrings cite audit IDs ("audit H3", "audit L6", "audit L8", "audit L9", "audit L10"). This is process history in code; the audit file is a release draft and will go. | [Verified] diff `ade2469`, `eaabda7`. | Delete the "(audit Xn)" fragments. The behavioural text that remains is enough. |
| L3 | Low | test/test_region.py:23,48,73,98,123,148,173,198 | The 8 replacement comments say "Resizing on both strands is not an identity under D14". That is too broad: active rows such as `(1, 7, "+", [None, 2, None, 6])` resize on both strands and ARE identities. Only a parity-changing resize on each strand breaks identity. | [Verified] lines 33-39 (even→even, active, passes). | "A parity-changing resize on each strand is not an identity under D14; pinned in `test_region_resize_flip_round_trip_is_not_identity`." |
| L4 | Low | test/test_dataframe.py:280-307 | No test covers a frame without a `strand` column, or a NaN / `pd.NA` strand. Both work today, but only because `self.copy(deep=True)` re-runs `__init__`, which re-adds `strand="."`. | [Verified] `del_probe.log`: after `del r["strand"]`, `bed_df` returns `strand="."`. `probe.log` case 5: `["-", NaN, pd.NA]` → `["-", ".", "."]`. | Optional: add one test with `del rdf["strand"]` and one with `pd.NA`, expect `"."`. |
| I1 | Info | — | The suite after the change is not measured. `bed_strand_fix/suite_after.log` is empty; the `make test` in the worktree was still running. Baseline at `02350b2`: 2 failed / 1713 passed / 3 skipped = 1718. | [Verified] `bed_strand_fix/suite_before.log`, `progress.md`. | Record the total when the run ends. The expected total is 1718 + 12 new test items = 1730 (see below). |

The expected count of new items is [Inferred]. Test items added: `test_rdfs_equal_rdf` (1),
`test_region_resize_identity` "-" rows (3), `test_region_resize_flip_round_trip_is_not_identity` (8).
The total is 12. No item was removed: the old rows were comments. Check this against the measured total.

## H3 checks

- [Verified] Red on old code: `red.log` gives 3 failed (`test_rdf_bed_df_columns`,
  `test_srdf_bed_df_columns`, `test_srdf_save_as_bed_roundtrip`) on `02350b2` code.
- [Verified] Green: `green.log` gives `test_dataframe.py` + `test_region.py` at `ade2469`:
  1 failed / 66 passed. The 1 failure is `test_get_one_hot_encoded_sequence`
  (missing GRCh38 reference, known baseline).
- [Verified] Strand values (`probe.log`):

  | case | `02350b2` | `ade2469` |
  |---|---|---|
  | RDF `-`,`+`,None | `.`,`.`,`.` | `-`,`+`,`.` |
  | `drop(columns="strand")` | `.` | `.` (constructor re-adds `.`) |
  | `rdf[["contig","start","stop"]]` | `.` | `.` |
  | constructed with no strand | `.` | `.` |
  | `-`, NaN, `pd.NA` | `.`,`.`,`.` | `-`,`.`,`.` |
  | empty frame | 4 empty columns | 4 empty columns |
  | `save_as_bed` text | `chr1\t100\t200\t.\n…` | `chr1\t100\t200\t-\nchr1\t300\t400\t+\nchr2\t500\t600\t.\n` |

- [Verified] SRDF: `test_srdf_save_as_bed_roundtrip` asserts the exact text
  `chr1\t100\t200\t-\nchr2\t300\t400\t+\n`, which passes at `ade2469`.
- [Verified] The expected values in `TestBedDf` are literals that come from the fixture strands, not from code output.

## Caller impact (`bed_df` / `save_as_bed` / `_critical_bed_columns`)

fragmentomics_tools at `ade2469` (`git grep`, `.claude/` excluded):

| caller | output changes? |
|---|---|
| `dataframe.py:474,497,501,552,1368` (`_critical_bed_columns`: `reorder_columns`, empty-frame init, `from_bed` empty path, SRDF `reorder_columns`) | No. The list is unchanged; `bed_df` appends `"strand"` locally. |
| `dataframe.py:951` `save_as_bed` → `bed_df` | Yes, for stranded frames (this is the fix). |
| `test/test_dataframe.py` `TestBedDf` | Updated in `eaabda7`. |
| Library code, `scripts/`, `background_model/` | No callers. [Verified] `git grep` |
| Docs: `API_DOCUMENTATION.md:208,251` (signatures only), `dataframe_layering_design.md:121-129`, `HANDOFF_NEXT.md:82,278,286` | No text claims strand `.`; nothing stale. |

/home/nathanboley/src/biomarker-projects (ripgrep, `.claude/worktrees` excluded):

| caller | output changes? |
|---|---|
| `projects/lupus/notebooks/fragmentomics/zdna_analysis.ipynb:10248,10252` | No. |
| `projects/lupus/notebooks/fragmentomics/fragment_length_comparison.ipynb:5470,5474` | No. |
| `projects/lupus/notebooks/fragmentomics/ultima_vs_illumina_flcomp.ipynb:4652,4656` | No. |
| `projects/mgh/fragment_length_comparison.ipynb:639,643` | No. |
| `projects/second_transplant/zdna_analysis.ipynb:10182,10186` | No. |
| `projects/ibd_consolidated/functional_elements/abc_enhancers/abc_enhancers.ipynb:74,84` (markdown stub) | No. |
| `tf_binding_site_classification/projects/ibd/notebooks/IBD_processing.ipynb:2774` | Not a caller: `dir()` output. |
| `ibd_consolidated/.../MVP_gene_expression.ipynb:1261,1265` | Not a caller: traceback output. |

Every real caller is `load_abc_rdf(path).query(...).bed_df.drop_duplicates()`.
[Verified] `ibd_consolidated/functional_elements/ccres/catlas.py:509` sets
`cCRE_df['strand'] = '.'` explicitly, so the strand is `.` before and after.
`drop_duplicates()` therefore gives the same rows.

**BED6 consumers:** none. No caller in either repo calls `save_as_bed`, and no
caller writes a `bed_df` to a file. No tool reads this output today, so the M2 hazard is latent.

## L5-L10

- **L5** [Verified] `test_to_tsv` builds the expected frame by hand (`1000+500i`,
  alternating strands) and uses `assert_frame_equal`.
- **L6** [Verified] `test_rdfs_equal_rdf` tests `equals_rdf`. The cross-ref answer is False.
  This holds because `Region.ref` is a dataclass field (`region.py:70`), `__eq__` compares
  every field (`region.py:734-737`), and `iter_regions` sets `ref=self.ref` (`dataframe.py:965`).
- **L7** [Verified] `assert rdf_lift_over.ref == "hg38"` was added.
- **L8** [Verified] All 8 commented rows were replaced by a comment (wording: L3).
  Each row is pinned as a non-identity in the new test, with the same
  `(start, stop, first_size)` set. Three `-` start rows were added. Hand computation, with
  `get_resize_start` (`region.py:398-411`): on `-`, odd→even gives `mid - n//2 + 1`, even→odd gives `mid - n//2 - 1`, and `mid = start + L//2`:
  - `(5,10,8)`: flip to `-`; L=5→8, odd→even: mid 7, 7-4+1 = 4 → 4-12. Flip to `+`; 8→5: mid 8, 8-2 = 6 → **6-11**. The test expects (6, 11).
  - `(2,8,3)`: flip to `-`; L=6→3, even→odd: mid 5, 5-1-1 = 3 → 3-6. Flip to `+`; 3→6: mid 4, 4-3 = 1 → **1-7**. The test expects (1, 7).
  - `(1,7,3)`: `-` 6→3: mid 4, 2 → 2-5. `+` 3→6: mid 3, 0 → **0-6**. The test expects (0, 6).
  - D14 cross-check of the `-` step: `-` region 1-6 has midpoint `6-1-2 = 3`. Resized
    3-5 has midpoint `5-1-1 = 3`. The site is kept, so the rule is D14-consistent, and
    the round trip is genuinely not an identity.
- **L9** [Verified] Even L=20000 (100000-120000) to 1001 on `-`: `110000-500-1 = 109499`
  → 109499-110500. D14 check: the source `-` midpoint is `120000-1-10000 = 109999`, and
  the output `-` midpoint is `110500-1-500 = 109999`. The site is kept. For `+`: 109500-110501,
  midpoint `109500+500 = 110000`, which equals the source `+` midpoint. The test is correct.
- **L10** [Verified] `.ref == "hg38"` was added. The coordinate assertion repeats `str()`,
  but it does no harm.

## Not applied

I made no edits. The worktree has a live `make test`, and the task forbids
work there. M1, L1 and L3 are text-only edits. L2 and L4 are optional.
