# fragmentomics_tools 2.0.0 — release notes (DRAFT)

Compared with `main` / 1.5.0 (`d54fb59`). Drafted from `version_2` at
`734b267`. Not yet released: `pyproject.toml` still declares `1.5.0`.

2.0.0 is a clean break. Removed methods are gone, with no deprecation period
and no compatibility shim. Everything that moved must be imported from its
new home (see B30).

Every entry carries an evidence tag. **[Verified]** means it was run on both
`main` and HEAD (scripts under
`/efs/analytics/nathanboley/em_evidence/version_2/docs_update/verify/`) or read in the code at
HEAD. **[Inferred]** means it follows from reading the code but was not run.
Strip the tags before publishing if you want.

---

## Highlights

- **Interval algebra is a module, not methods.** `fragmentomics_tools.intervals`
  has five free functions backed by `bioframe`: `overlap_indices`, `overlaps`,
  `nearest`, `cluster`, `merge`. Thirteen `bedtools`-backed `RegionDataFrame`
  methods are gone. The library no longer needs `pybedtools` or the
  `bedtools` binary. (`7856498`, `63ae010`, `4115857`, `5f6f11d`)
- **Geometry is a module.** Resizing, truncation, expansion, summit centring
  and binning live in `fragmentomics_tools.geometry`; the `RegionDataFrame`
  methods delegate to it. `FlDist` lives in `fragmentomics_tools.fldist`.
  (`01eff15`)
- **One reference per frame.** Operations between objects with different refs
  raise. Only `lift_over` changes a frame's ref. Attaching fragments checks
  the h5 against the frame's ref. (`6ee4f68`…`d50fe64`)
- **Sites line up across strands (owner rule D14).** A site lands at the same
  5'->3' index on both strands: `center_on_summit`, `Region.midpoint` and
  `RegionFragmentArray.midpoint_0` follow it. (`e317266`, `eb0a8ce`, `615adc3`,
  `a85f268`)
- **`bin_regions_into_windows` has one behaviour.** `mode` is gone; regions
  must already fit, and no window leaves its parent. (`94de686`, `b72bf36`)
- **Bad input raises `ValueError`, not `AssertionError`.** These checks now
  survive `python -O`. (`198a827`, `1e017c0`, `3737d50`)
- **Import is lighter.** `import fragmentomics_tools.dataframe` loads 1,679
  modules, down from 2,779 on `main`. [Verified, `biomarker_env`]

---

## Breaking changes and migration

Notation: `a`, `b` are `RegionDataFrame`s on the same ref; `from fragmentomics_tools import intervals`.

### Removed `RegionDataFrame` interval methods (`7856498`)

`overlap_indices` and `nearest` return **row positions** (`a_pos`, `b_pos`),
not index labels (`63ae010`). Select rows with `a.iloc[...]`. This stays
correct when labels repeat, as they do after `bin_regions_into_windows`.

**B1. `drop_overlapping_regions` removed.**
- Old: `a.drop_overlapping_regions(b)`
- New: `a.iloc[intervals.overlap_indices(a, b, how="anti").a_pos]`
- Why: interval algebra moved to free functions; `bioframe` replaced
  `pybedtools`. [Verified: method absent at HEAD; replacement pinned by
  `test_drop_overlapping_regions_replacement`]

**B2. `join_on_overlap` removed.**
- Old: `a.join_on_overlap(b, sorted=False, rsuff="other", **intersect_kwargs)`
  — one row per A/B pair, B's columns suffixed `_other`.
- New: `idx = intervals.overlap_indices(a, b)`, then `a.iloc[idx.a_pos]` and
  `b.iloc[idx.b_pos]`. The pair frame also carries `overlap_bases`.
  `how=` gives `inner`/`left`/`right`/`outer`/`anti`; `min_frac_a`,
  `min_frac_b`, `reciprocal` and `same_strand` replace the bedtools
  `-f`/`-F`/`-r`/`-s` kwargs.
- Why: the method serialised frames to BED text to carry columns through a
  backend that cannot hold them. [Verified]

**B3. `merge_regions` removed.**
- Old: `a.merge_regions(**bedtools_kwargs)`
- New: `intervals.merge(a, min_dist=0)`. `min_dist=0` joins book-ended
  intervals (`bedtools merge -d 0`); `min_dist=None` joins only overlapping
  ones. The result has `contig`, `start`, `stop` and `strand` ("." unless
  `same_strand=True`). [Verified]

**B4. `overlaps_rdf` removed.**
- Old: `a.overlaps_rdf(b, max_distance=N)`
- New: `intervals.overlaps(a, b, pad=N)` — a per-row boolean Series aligned to
  `a`. A pair matches when the gap is strictly less than `pad`.
- [Verified: identical masks for N in {0,1,2,5,6,7} on a toy frame;
  [Inferred] identical in general, since both expand B by N on each side and
  test half-open overlap.]

**B5. `intersect_with_bed` removed.**
- Old: `a.intersect_with_bed(path)`
- New: `intervals.overlap_indices(a, RegionDataFrame.from_bed(path, ref=a.ref))`
- Why: interval functions never take a file path; load first. [Verified]

**B6. `get_overlapping_base_counts`, `bases_overlap_with_bed`,
`bases_overlap_with_beds`, `overlaps_with_bed`, `overlaps_with_beds` removed.**
- Old: `a.get_overlapping_base_counts(path)["counts"]` / `["max_counts"]`;
  `a.bases_overlap_with_bed(path)`; `a.overlaps_with_bed(path, invert, min_size)`
- New:
  ```python
  b = RegionDataFrame.from_bed(path, ref=a.ref)
  ob = intervals.overlap_indices(a, b).groupby("a_pos").overlap_bases
  counts = ob.sum().reindex(range(len(a)), fill_value=0)      # was ["counts"]
  max_counts = ob.max().reindex(range(len(a)), fill_value=0)  # was ["max_counts"]
  mask = max_counts > min_size                                 # was overlaps_with_bed
  ```
  The `*_beds` forms become a list comprehension over paths.
- Why: no live callers; statistics are a `groupby` at the call site.
  [Inferred from the removed code; not run]

**B7. `get_interval_dict` removed.** No replacement; it existed only to serve
`overlaps_rdf`. [Verified absent]

**B8. `intersect_with_rdf` removed.** It was already a stub that raised
`AttributeError`. Use B2. [Verified]

**B9. `get_fragment_coverage_sum`, `get_fragment_coverage_track` (and their
`_`-prefixed helpers) removed.** No replacement in the library; they had no
live callers. For a fragment BED, count hits with
`intervals.overlap_indices(a, from_bed(path, ref=a.ref)).groupby("a_pos").size()`;
for h5 data, attach fragment arrays. [Verified absent]

### Removed for scope (`28598e7`, `7856498`)

**B10. `label_balanced` removed from `RegionDataFrame` and `SampleDataFrame`,
with `get_indices_of_balanced_labels`.**
- Old: `df.label_balanced("label", random_state=1)`
- New: no library replacement. A call-site equivalent (different random draws):
  ```python
  labels = df["label"].to_numpy()
  n = pd.Series(labels).value_counts().min()
  rng = np.random.default_rng(seed)
  pos = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == v), n, replace=False)
                                for v in np.unique(labels)]))
  df.iloc[pos]
  ```
- Why: owner decision; minority-class downsampling is not interval algebra.
  It had about 30 notebook call sites. [Verified: method absent; snippet run]

### Changed signatures

**B11. `from_beds_merged` lost `bed_filter_callback`, and merges a single file
too.**
- Old: `RegionDataFrame.from_beds_merged(files, ref, chroms=None, bed_filter_callback=None)`
- New: `RegionDataFrame.from_beds_merged(files, ref, chroms=None)`. To filter,
  load with `from_bed`, filter the frame, `RegionDataFrame.concat`, then
  `intervals.merge`.
- **Result change for one file:** on `main` a single path returned
  `from_bed(path)` unmerged, with all its columns. It now merges and returns
  `contig`, `start`, `stop`, `strand="."`. Several files behave as before.
- [Verified: one 4-row BED gave 4 rows with name/score/strand on `main` and 2
  merged rows on HEAD]

**B12. `attach_blacklist_regions` lost `rsuff` and never mutates.**
- Old: `a.attach_blacklist_regions(path, rsuff="other")` — mutated `a` and
  returned it when nothing overlapped; returned a new frame otherwise.
- New: `a.attach_blacklist_regions(path)` — always a new frame. The column is
  assigned by row position, so windows that share a parent's index label are
  no longer annotated together (`c36b901`). [Verified]

**B13. `bin_regions_into_windows` lost `mode`.**
- Old: `rdf.bin_regions_into_windows(window_size, mode="valid"|"exact"|"full", stride=None)`
  (`mode` was required; keyword-only on `SampleAndRegionDataFrame`).
- New: `rdf.bin_regions_into_windows(window_size, stride=None)`. Passing
  `mode=` raises `TypeError`.
- Each region now yields `(L - window_size) // stride + 1` windows of exactly
  `window_size` bp, all inside it. It raises `ValueError`, naming the row,
  unless `L % stride == 0` and `L >= window_size`.
- Migration:
  - `mode="exact"`: drop `mode`. If `stride < window_size`, the window count
    changes: old `exact` emitted `L / stride` windows and the last ones
    overhung the parent by `window_size - stride` bp. Measured on
    `chr1:1000-2000`, `window_size=200`, `stride=100`: 10 windows ending at
    2100 on `main`, 9 ending at 2000 on HEAD. [Verified]
  - `mode="valid"`: drop rows with `L < window_size`, then
    `rdf.resize_regions(stride * (rdf.region_lengths // stride)).bin_regions_into_windows(window_size, stride)`.
    This is a strand-aware centre trim, **not identical** to the old trim.
    With `E = stride * (L // stride)`, it moves 1 bp against the old rule on
    strand `+`/`.` when `L` is even and `E` odd, and on strand `-` when `L` is
    odd and `E` even. [Verified on 4 rows, `window_size=3`; rule from the
    `geometry.bin_regions_into_windows` docstring]
  - `mode="full"`: no replacement (no consumer). Widen with `resize_regions`
    first if you need it.
- With a positional annotation attached (e.g. fragment arrays),
  `bin_regions_into_windows` applies `on_resize` to every window and never
  refuses, because every window lies inside its parent (B75).
- Why: one rule, no silent trim, no overhang. (`94de686`, `b72bf36`)

### Results that change for the same call (D14 and fixes)

**B14. `center_on_summit` moves minus-strand, even-length rows by 1 bp.**
- The summit now lands at 5'->3' index `L // 2` on every strand. Plus-strand,
  strandless and odd-length rows do not move. Minus-strand rows with even `L`
  start 1 bp later.
- Example: `chr1:100-110`, strand `-`, summit 105 → `100-110` on `main`,
  `101-111` on HEAD. (`e317266`) [Verified]
- Any meta-profile built from both strands shifts on the minus side.

**B15. `Region.midpoint` is strand-aware.**
- Minus strand: `stop - 1 - length // 2`, one base lower than before for even
  lengths. `Region("chr1", 100, 110, "-").midpoint` was 105, is 104.
  (`eb0a8ce`) [Verified]
- Propagates to `RegionFragmentArray.midpoint`, `RegionFragmentArray.midpoint_0`
  and `RegionFragmentMatrix.midpoint`, which forward to it. `Fragment.midpoint`
  is unchanged. [Inferred from commit message and code]

**B16. `RegionFragmentArray.midpoint_0` is an index in the array's own data
order.**
- On a flipped array (after `reverse_strand()`), it now indexes the site in
  data order: `region.stop - 1 - <pre-flip region.midpoint>`. An oriented
  minus-strand site sits at `length // 2`. On an unflipped array it is
  `region.midpoint - region.start`, which moves with B15.
- Example, unflipped, `chr1:100-110` strand `-`: 5 on `main`, 4 on HEAD.
  (`615adc3`, `a85f268`) [Verified]

**B17. `intersect_region_dataframes` is removed.**
- Migration: `intersect_region_dataframes([a, b, c])` becomes
  `a.intervals.overlapping(b, c)`.
- The result is a subset, not a join: the rows of `a` that overlap every
  other frame, once each, with `a`'s type, columns, index and row order.
  On `main` the function returned one row per A/B overlap pair from
  `join_on_overlap`, with B's columns suffixed `_other`.
- `sort=` is gone. Sort `a` first if you need sorted output.
- A bare frame or a one-frame list returned the frame itself;
  `a.intervals.overlapping()` returns a copy. An empty list raised
  `ValueError`; the accessor always has a frame, so that case cannot occur.

**B18. `bed_df` / `save_as_bed` write BED6 for `RegionDataFrame` and
`SampleAndRegionDataFrame`.**
- Columns: `contig`, `start`, `stop`, `name`, `score`, `strand`. `name` and
  `score` come from the frame's own columns when present, else `.` and `0`.
  `strand` is each row's strand; a missing strand is `.`. `save_as_bed`
  writes no header. (`14aecb9`) [Verified]
- A NaN/None/`pd.NA` in a present `name` column is written as `.`; in a
  present `score` column it is written as `0`, the same as a missing
  strand. A present score is written unchanged. A `score` column that is
  only float because of a NaN writes without a trailing `.0` when every
  present value is integral; a genuinely fractional score stays as
  written, and `bedToBigBed` needs an integer score, not a fractional
  one. [Verified: `test/test_dataframe.py::TestBedDf`]
- A `SampleAndRegionDataFrame` does not write `sample_id`, `frag_h5` or any
  other non-BED column. (`12a76db`, `14aecb9`) [Verified]
- The file is BED6, so `RegionDataFrame.from_bed` and `bedtools` read the
  strand back from column 6. (`14aecb9`) [Verified: round-trip and
  `bedtools intersect -s` tests]
- Breaks: code that reads 4 columns by position gets `name` in column 4,
  not the strand. Column 4 is `.` unless the frame has a `name` column.
  `bed_df.drop_duplicates()` keys on all six columns, so rows that differ
  only in strand, `name` or `score` stay distinct. (`14aecb9`) [Verified]
- Migration: select fields by name (`bed_df[["contig", "start", "stop",
  "strand"]]`), or read column 6 for the strand. Drop `name` and `score`
  first if `drop_duplicates()` must key on coordinates and strand only.

### New errors

**B19. Cross-ref combination raises `ValueError`.**
- `pd.concat`, `DataFrame.merge`, `DataFrame.join` and `pd.merge` on two
  ref-carrying frames with different refs raise. On `main`, `pd.concat`
  silently kept the first frame's ref. `RegionDataFrame.concat` and `&` keep
  raising, with a one-line message. A plain DataFrame or Series carries no
  ref and never conflicts. (`6412c20`, `7e54720`) [Verified]
- Message: `Can not combine objects with different references (pd.concat,
  merge and join all combine through concat): 'hg38' vs 'hg19'`.
- Migration: `lift_over` one frame first.

**B20. Attaching fragments checks the h5 against the frame's ref.**
- `RegionFragmentArray.from_fragments_h5(..., check_ref=True)` raises
  `ValueError` when the h5's recorded length for `region.chrom` differs from
  `CONTIG_LENGTHS[region.ref]`. `load_fragment_arrays` and
  `attach_fragment_arrays` check each h5 once per process. `ref="NA"` is not
  checked; a contig missing on either side is not compared. (`60d4640`,
  `7e54720`) [Verified by reading code; covered by
  `test/fragment_array/test_load_fragment_arrays_handle_reuse.py`]
- **Watch for:** `Region(...)` defaults to `ref="hg38"`. Code that builds a
  `Region` without `ref` and loads an hg19 h5 now raises. Pass `ref=`
  explicitly. The band-model Phase A loader hit exactly this (`47c8701`).
- Escape hatch: `check_ref=False` on `from_fragments_h5`.

**B21. `resize_regions` validates `new_size`.** (`198a827`, `1e017c0`) [Verified]
- `new_size < 1` raises `ValueError`, naming the row. On `main`, 0 gave
  zero-length regions.
- A Series `new_size` whose index is not exactly the frame's index raises.
  On `main` it matched by label. Pass `new_size.to_numpy()` (by position) or
  `new_size.reindex(rdf.index)` (by label).
- A list, tuple or array must have one entry per row; a length-1 sequence no
  longer broadcasts. A plain list now works (it raised `TypeError` on `main`,
  `1b3cb88`).

**B22. Negative amounts raise `ValueError`, not `AssertionError`.**
`expand_regions`, `truncate_regions` (and the `geometry` free functions),
`Region.truncate` and `FragmentArray.truncate`. (`1e017c0`) [Verified]

**B23. `RegionFragmentArray.subset_by_region` refuses more, with `ValueError`.**
- It raises on a flipped array (`is_flipped=True`): the subregion is genomic
  but a flipped array's data runs right-to-left, so the trims landed on the
  wrong ends. Subset first, then orient. (`fa1a5e3`) [Verified by reading code]
- A subregion that is not inside `self.region` raises `ValueError` instead of
  a bare `assert`, which `python -O` stripped (and then returned the array
  unchanged). (`3737d50`) [Verified by reading code]

**B70. Three errors now raise their intended type.** [Verified]
- `Region.five_prime_shift` and `three_prime_shift` on a strandless region
  raise `TypeError`. They raised `AssertionError("Unreachable ...")`.
- `Region.resize` past a contig end raises `OutOfBoundsError` with the
  contig length for the region's `ref`. It raised `KeyError: 'chr1'`.
- `FragmentArray.__add__` raises `ValueError` on a `max_frag_len` or shape
  mismatch, with both values in the message. It raised `AssertionError`, and
  the `max_frag_len` message printed its placeholders literally.
- `RegionFragmentArray.__add__` makes the same two checks. On a length
  mismatch it raised `AssertionError`, and under `python -O` it summed the
  arrays silently. On a `max_frag_len` mismatch it raised nothing and kept
  one of the two values. [Verified: `test_region_add_*` in
  `test/fragment_array/test_fragment_array.py`]

### Fixes that change results

**B71. `FragmentArray ==` and `RegionFragmentArray ==` ignore fragment
order.** [Verified]
- Two arrays holding the same fragments in a different order now compare
  equal. On `main` the comparison was order-sensitive: it meant to sort both
  operands first but discarded the sorted copies.
- Neither operand is modified.
- `sort_in_place` is renamed `sorted_copy`. It always returned a sorted copy
  and never sorted in place. The sort keys are now start, stop, fragment
  strand, the methylation counts and, last, weight (on `main`: start, stop,
  weight, then the methylation counts). Weight is last because `==` compares
  weights with `numpy.allclose` (`rtol=1e-05`, `atol=1e-08`) and every
  other field exactly. [Verified:
  `test_eq_weights_within_tolerance_do_not_decide_order` in
  `test/fragment_array/test_fragment_array_eq.py`]
- Migration: replace `fa.sort_in_place()` with `fa.sorted_copy()`.

**B72. `bin_regions_into_windows` works on a frame with a named index.**
[Verified]
- On `main` it raised `KeyError: "None of ['index'] are in the columns"`.
  The output keeps the input index name and repeats each label once per
  window.
- A `MultiIndex` raises `ValueError`. Call `reset_index()` first.
- A column named `index` raises `ValueError`. On `main` its values silently
  replaced the index labels, and the real index came back as a `level_0`
  column. [Verified: `test_refuses_column_named_index` in
  `test/test_region_dataframe_ops.py`]

**B73. `RegionFragmentArray.subset_by_region` gives a strandless array the
subregion's strand.** [Verified]
- On `main` the result kept the array's own strand, so a strandless array
  stayed strandless. Re-centring strandless rows onto a minus-strand motif
  then left `make_data_direction_match_strand()` unable to orient them.
- The change is metadata only. The data stays in genomic order and
  `is_flipped` stays `False`; orient afterwards as before.
- A same-strand subregion keeps the strand. A `+`/`-` mismatch still raises
  `ValueError`. [Verified: `TestSubsetStrand` in
  `test/test_positional_annotation.py`]

**B24. `Region.intersect` keeps `ref`.** It built its `Region` without
`ref`, so it defaulted to hg38. On an hg19 frame, any SRDF fragment-array
subset (resize, truncate, bin) past an hg38 contig end raised.
`Region.intersects` and `is_subregion` inherit the fix. (`6ee4f68`)
[Verified]

### Structural and import changes

**B25. Required-column validation removed.** `_required_columns` and
`_additional_required_columns` are gone, with the assert in
`DataFrameBase.__init__`. Column subsets, `groupby().first()`, `describe()`
and `.T` now work. A `SampleDataFrame` without `frag_h5` now constructs
instead of raising `AssertionError`, so a missing column fails later, at
use. (`12a76db`) [Verified]

**B26. `DataFrameBase.to_string` override removed.** Output comes from the
inherited pandas method. (`12a76db`) [Verified absent; output equality not
checked]

**B27. `Region.intersect_with_bed` and `Region.get_bed_coverage_array`
removed.** No live callers. A per-region tabix fetch is
`TabixBedReader(path).fetch(chrom, start, stop)`; pass the records to
`region.get_coverage_array(...)`. [Inferred from the removed code]

**B28. `fragmentomics_tools.dataframe` no longer re-exports
`RegionFragmentArray`, `FragmentArray` or `merge_fragment_arrays`** (they
are imported lazily inside methods). Import them from `fragmentomics_tools`
or `fragmentomics_tools.fragment_array`. [Verified:
`fragmentomics_tools.dataframe.RegionFragmentArray` raises `AttributeError`
at HEAD]

**B29. `pybedtools` is no longer a library dependency; `bioframe` is.**
`pyproject.toml` and `recipe/recipe.yaml` swap them. The `bedtools` binary
is not needed to import or use the library. `environment.yml` keeps
`pybedtools` for `scripts/band_model/build_inactive_regions.py`.
[Verified: no `pybedtools`, `sklearn`, `intervaltree` or `bioframe` in
`sys.modules` after importing `dataframe`, `intervals` and `geometry`]

**B30. `FlDist` and `windowed_range` moved; `dataframe` no longer exports
them.** `FlDist` lives in `fragmentomics_tools.fldist` and `windowed_range`
in `fragmentomics_tools.geometry`. `from fragmentomics_tools.dataframe import
FlDist` now raises `ImportError`. Migration:
`from fragmentomics_tools.fldist import FlDist` and
`from fragmentomics_tools.geometry import windowed_range`. The owner chose
the clean break over a shim on 2.0.0 day (2026-12-04); the known callers in
`biomarker-projects` (3 scripts, 16 notebooks) are migrated in a companion
branch there.

### Sequence methods (`55a2f04`)

**B31. `RegionDataFrame.get_one_hot_encoded_sequence` and
`attach_one_hot_encoded_sequence` folded into `get_sequence` /
`attach_sequence`.**
- Old: `rdf.get_one_hot_encoded_sequence(fasta_path, ...)`,
  `rdf.attach_one_hot_encoded_sequence(fasta_path, ...)`
- New: `rdf.get_sequence(fasta_path, one_hot=True, ...)`,
  `rdf.attach_sequence(fasta_path, one_hot=True, ...)`. The Series names and
  attached column names are unchanged: `sequence` for bytes,
  `one_hot_encoded_sequence` for one-hot.
- `reverse_complement_sequence_if_minus_strand=True` without `one_hot=True`
  still raises `NotImplementedError`.
- `Region.get_one_hot_encoded_sequence` is unchanged.
- Every argument after `fasta_path` on `get_sequence`, `attach_sequence` and
  `get_pfm` is now keyword-only, so a positional `one_hot`/padding/strand
  argument raises `TypeError` instead of landing on the wrong parameter.
- [Verified: `TestSequence` in `test/test_dataframe.py`]

**B32. `RegionDataFrame.get_pfm` takes `fasta_path`; `get_pwm` removed.**
- Old: `rdf.get_pfm()` and `rdf.get_pwm()` always raised `TypeError` (the
  FASTA was never passed on).
- New: `rdf.get_pfm(fasta_path)`. Minus-strand regions are still
  reverse-complemented by default. For the PWM use
  `rdf.get_pfm(fasta_path).pwm`.
- [Verified: hand-counted PFMs on a 10-base FASTA,
  `TestSequence.test_get_pfm_*`]

### Removed: no callers, or always raised (`d6041e5`)

None of these had a caller in this repo or in `biomarker-projects` `.py`
files. [Verified: `git grep` of both repos]

**B33. `RegionDataFrame` constructors and helpers removed.**
- `from_fname_s3_or_local` (also on `DataFrameBase`; it emitted
  `DeprecationWarning`): use `RegionDataFrame.from_bed(path, ref=...)` for a
  BED, or `RegionDataFrame(pd.read_table(path), ref=...)`.
  `GeneExpression.from_fname_s3_or_local` is a separate method and stays.
- `rdf_from_bed3(fname, ref, nrows, label)`: use
  `RegionDataFrame.from_bed(fname, ref=ref)` and add columns.
- `from_random_regions(size, region_lengths, ref, chroms=None)`: use
  `RegionDataFrame.from_regions([Region.random(region_lengths, ref, chroms) for _ in range(size)], ref=ref)`.
- `split_on_query(query)`: use `rdf.query(q)` and `rdf.query(f"not ({q})")`.

**B34. `dataframe.NUM_CORES` and `dataframe.DEFAULT_MIN_MAPQ` removed.**
Define your own. `fragmentomics_tools.constants.DEFAULT_MIN_MAPQ` (value 0)
is unchanged; the removed `dataframe` one was 10.
[Verified: `changelog_snippets.py`]

**B35. `FragmentArray` methods removed.**
- `pct_meth_cpgs` and `filter_by_methyl`: both always raised
  `AssertionError`. No replacement.
- `to_fragment_matrix()`: use the `fragment_matrix` property.
- `split_into_2_nonoverlapping_fas(sample_size, seed)`: use
  `split_into_nonoverlapping_fas([sample_size, fa.n_fragments - sample_size], seed=seed)`.
  The old default, when `sample_size` was omitted, was
  `fa.n_fragments // 2`; pass it explicitly now.
[Verified: `changelog_snippets.py`]

**B36. `RegionFragmentArray.from_fname` removed, with
`fragment_array.DEFAULT_MIN_SCALING_FACTOR` and `DEFAULT_MAX_SCALING_FACTOR`.**
It always raised `TypeError`. Use `RegionFragmentArray.from_fragments_h5`.

**B37. `fragment_array.get_start_end_densities` and
`unpack_starts_and_stop_vals` removed.** No replacement.
`frag_len_midpoint_dense_array_to_start_stops` stays.

**B38. fbio annotation helpers removed from `Region`.**
`intersect_annotation`, `get_annotation_coverage_array`,
`get_overlaps_repeat_or_blacklist_mask_array`, `plot_annotations`, and the
module cache `region.CACHED_READERS`. They needed `fbio`. Migration: load
the annotation with `RegionDataFrame.from_bed(path, ref=...)`, then use
`intervals.overlaps(a, annotation)` for a mask or
`intervals.overlap_indices(a, annotation)` for the pairs.
[Verified: `changelog_snippets.py`]

**B39. BED-line and intersection helpers removed from `region`.**
- `regions_intersect(x_chrom, x_start, x_stop, y_chrom, y_start, y_stop)`:
  use `Region(...).intersects(other)`.
- `Region.to_bed3_line`, `to_bed6_line`, `bed_strand` are gone.
  `RegionDataFrame.from_regions(regions, ref=...).save_as_bed(path)` is NOT
  equivalent: it writes 4 columns and strand `.` for every row. For the old
  3- and 6-column line text, build it with pandas instead. Convert to a plain
  `pandas.DataFrame` first: selecting columns on a `RegionDataFrame` adds
  `strand` back.
  - BED3: `pd.DataFrame(rdf)[["contig", "start", "stop"]].to_csv(path, sep="\t", header=False, index=False)`
  - BED6: `pd.DataFrame(rdf).assign(name=".", score=1000, strand=rdf.strand.fillna("."))[["contig", "start", "stop", "name", "score", "strand"]].to_csv(path, sep="\t", header=False, index=False)`
- `region.GLOBAL_FASTA_FILE_CACHE`: unused; no replacement.
- [Verified: `scripts/check_bed_line_migration.py` extracts the two lines
  above from this file, runs them, and compares the output to the old
  `to_bed3_line`/`to_bed6_line` (strand `+`, `-`, `.`, `None`); identical
  line text]

### Removed: callers only in tests (`7fd847c`)

None of these had a caller in this repo or in `biomarker-projects` `.py`
files outside their own tests. [Verified: `git grep` of both repos]

**B40. `RegionDataFrame.to_tsv`, `split` and `iter_region_row` removed.**
- `rdf.to_tsv(path, columns=cols)`: use
  `rdf.to_csv(path, sep="\t", columns=cols, index=False)`. The header is
  written by default, as before.
- `rdf.split(n)`: use
  `[rdf.iloc[pos] for pos in np.array_split(np.arange(len(rdf)), n)]`.
  The section sizes match: the first `len(rdf) % n` sections get one extra row.
- `for region, row in rdf.iter_region_row()`: use
  `for region, row in zip(rdf.iter_regions(), rdf.itertuples())`. The rows
  are namedtuples, not Series. `iter_regions` sets `strand` from the `strand`
  column, so the frame needs one; `iter_region_row` ignored strand.

**B41. `SampleDataFrame.dropna` override removed.** The inherited pandas
`dropna` returns a `SampleDataFrame`. The override ignored `inplace=True`:
it returned a new frame and left `sdf` unchanged. Now `inplace=True` drops
the rows from `sdf` and returns `None`. [Verified:
`TestSampleDataFrameDropna` in `test/test_sdf_findings.py`]

**B42. `FragmentArray.oversampled` and `sampled_to_frac` removed.**
`oversampled(n)` passed a negative `size` for every `n > n_frags`, so it
raised. No replacement. For `frac < 1`, `sampled_to_frac(frac, random_state)`
equals `fa.downsampled(n=round(frac * fa.n_frags), random_state=random_state)`.
For sampling with replacement use `fa.sample_with_replacement(n)`.
[Verified: `changelog_snippets.py`]

**B43. `RegionFragmentArray.save` and `load` removed.** No replacement.
Rebuild arrays with `RegionFragmentArray.from_fragments_h5`.

**B44. `Region.liftover` and `get_subregion_from_jitter_and_strand`
removed.**
- `region.liftover(lo)`: use `region.convert_region(lo)`.
- `region.get_subregion_from_jitter_and_strand(size, jitter, strand)`: use
  `Region(region.chrom, s, s + size, strand, region.ref)` with
  `s = Region.get_resize_start(region.start, region.length, size, strand) + jitter`.
[Verified: `changelog_snippets.py`]

### Plotting (`plot/tracks.py`)

Rendering tests: `test/test_plot_tracks.py`.

**B60. `StrandSplitCoverageTrack` draws three series and forwards all
keyword arguments.** It now overlays plus-strand, minus-strand and
minus-minus-plus coverage (a `CoverageDifferenceTrack`). `**kwargs` such
as `fraction` and `smooth_window` go to all three sub-tracks; before, the
two strand tracks got them and there was no difference series. The
colours come from `colors=(fwd, rev, difference)`, default
`STRAND_SPLIT_COLORS`, which read on a dark background; before they were
hardcoded black and green. Sub-track names are `"fwd strand"`,
`"rev strand"` and `"rev - fwd"`. `fa` and `name` are the only positional
or required arguments; extra positional arguments raise `TypeError`. On an
array oriented with `make_data_direction_match_strand`, minus is the
template strand, so the third series is template minus coding.
`n_boot_coverage` and `seed` go to the two strand tracks only.
`CoverageDifferenceTrack` draws its zero line in mid-grey, raises
`ValueError` for `n_boot_coverage > 0` because a signed difference cannot be
resampled, and raises its own `ValueError` for a 1-D coverage array input.

**B61. `CoverageTrack(n_boot_coverage=0)` is the default, and `seed=`
seeds the resamples.** The old default drew 25 multinomial resamples per
line from an unseeded generator, so two renders of one call differed.
Every `CoverageTrack` (and `MidpointCoverageTrack`, `EndpointCoverageTrack`,
`SummedEndpointsCoverageTrack`) built without `n_boot_coverage` now draws
one line instead of 26. A default `CoverageDifferenceTrack` rendered only
when the difference summed to 0 or less and raised `ValueError` otherwise;
it now always renders. This includes the five
coverage tracks of `FragmentArray.make_tracks` and `FragmentArray.plot`.
To keep the resamples, pass `n_boot_coverage=25`; add `seed=` to make them
reproducible. `CoverageTrack` also accepts a precomputed 1-D coverage
array as `input`, plotted as given; `strand`, `fraction` or
`n_boot_coverage > 0` with an array raises `ValueError`. It no longer deep-copies a fragment array input.

**B62. A `CoverageTrack` legend label is its `name`.** The label was
`"<name> | <type> coverage | (<n> sm win)"`, and `" | <type> coverage ..."`
for an unnamed track. `legend_suffix=True` restores the suffix. An
unnamed track, or one with several coverage types, labels each line
`"<type> coverage"`.

**B63. `Tracks.plot` tick labels are integers and the title sits above
the top track.** Tick labels were formatted from floats (`"1000.0"`,
`"-16384.0"`); default tick positions are now rounded to integers. The
figure title was pinned at the figure edge (`y=1.0`); it is now 4 points
above the top track's title. New arguments: `x_origin=` (labels read
`position - x_origin`; the default stays the centre of an `"NA"`
pseudo-region and 0 otherwise), `xticks=` (positions relative to
`x_origin`; ticks outside the plotted region are dropped), `xlabel=` (replaces the contig name, which is `"NA"` for a
pseudo-region) and `ylabel=` (every track). `GenomeTrack.plot` takes
`x_origin=` and `xticks=` too. `VLine`s, data and `plot_region` stay in
data coordinates.

**B64. A `VLine` is drawn once, with its `linewidth`.**
`GenomeTrack.plot` drew each track `VLine` twice and ignored `linewidth`;
an `OverlaidTracks` copied its children's `vlines` and `lines` and drew
them again, four draws in all. `VLine.draw(ax)` is now the only draw
path. `GenomeTrack._plot_extras` is removed. `OverlaidTracks.vlines` and
`.lines` start empty; read a child's own list instead. A `VLine` with
`alpha < 1` now looks lighter, because it is no longer drawn over itself.

**B65. Default line colours that were black are now bright, so they read
on a dark background.** `CoverageTrack.coverage_type_to_color` defaulted
`"midpoint"`, `"summed_endpoints"` and `"fragment"` to black; they are now
`"white"`, `"#ffd43b"` and `"#51cf66"`, and `"left_endpoint"`/`"right_endpoint"`
change from `"red"`/`"blue"` to `"#ff6b6b"`/`"#4dabf7"`. An `OverlaidTracks`
gave each uncoloured sub-track black by setting its `color`, so a second
render drew black; it now leaves sub-tracks unchanged and draws each
uncoloured one in the next `OVERLAY_COLORS` entry that no coloured sub-track
uses. A `CoverageTrack` with several coverage types keeps its per-type
colours. `VLine.color` and `PeakTrack.color`
default to `"white"` instead of `"black"`. `TfRegionTrack` and
`MultiRegonTfRegionTrack` draw their `"+/- strand split"` reference line in
mid-grey (`"0.6"`) instead of black, matching `CoverageDifferenceTrack`'s zero
line.

**B66. `smooth1d(arr, None)` returns `arr` unchanged instead of raising
`TypeError`.** The `window_len > len(arr)` comparison ran before the
`window_len is None` check, so `None > len(arr)` raised. `None` now means no
smoothing, checked first.

**B67. `CoverageTrack._build_coverage(fraction=...)` honours its own
`fraction` argument.** It tested `self.fraction` instead of the `fraction`
parameter, so calling `_build_coverage` with a `fraction` that differed from
`self.fraction` raised `ValueError` or silently used the wrong one.

**B68. `GenomeTrack.__add__` flattens an existing `OverlaidTracks` instead of
nesting it.** `a + b + c` built `OverlaidTracks([OverlaidTracks([a, b]), c])`;
each overlay level assigned `OVERLAY_COLORS` from index 0, so `b` and `c` drew
the same colour. `__add__` now appends to the flat `tracks_to_overlay` list of
either side that is already an `OverlaidTracks`, so `a + b + c` and
`sum([a, b, c])` give as many distinct colours as a flat
`OverlaidTracks([a, b, c])`.

**B69. `OverlaidTracks`'s free-colour list now excludes a multi-type
sub-track's per-type colours.** The `taken` set only read each sub-track's
single `color`, so an uncoloured multi-type `CoverageTrack` (e.g.
`EndpointCoverageTrack`) could collide with another sub-track assigned the
same colour from `OVERLAY_COLORS` as one of its own `coverage_type_to_color`
entries.

### Positional annotations follow geometry (`34c18cc`, `d8aa783`, `8737d19`)

A positional annotation is any column value satisfying
`fragmentomics_tools.annotation.PositionalAnnotation`; `RegionFragmentArray`
is one. The rules below apply to any `RegionDataFrame` and any column name.

**B74. `inplace` removed from the geometry family.**
- Removed from `_resize_region_boundaries`, `center_on_summit`,
  `center_regions_on_tf_motif`, `expand_regions`, `resize_regions` and
  `truncate_regions`, on the methods and on the `geometry` free functions.
  Passing `inplace=` raises `TypeError`.
- Old: `rdf.resize_regions(100, inplace=True)`
- New: `rdf = rdf.resize_regions(100)`.
- `RegionDataFrame.sort(inplace=...)` keeps its `inplace`.
  [Verified: signatures read with `inspect.signature` at HEAD;
  `docs_phase/verify_s1.py`]

**B75. `SampleAndRegionDataFrame` has no geometry overrides; the `geometry`
free functions and the methods take one path.**
- `SampleAndRegionDataFrame` defines no `_resize_region_boundaries`,
  `expand_regions`, `resize_regions`, `bin_regions_into_windows` or
  `lift_over`. Every geometry entry point (those four, `truncate_regions`,
  `center_on_summit`, `center_regions_on_tf_motif`) discovers positional
  annotation columns and applies `on_resize` to each row, or refuses (B76).
- **Result change:** on `main`, `geometry.resize_regions(srdf, ...)` called
  directly left an attached `fragment_array` column at its old extent. It now
  follows, or refuses, exactly as the method does.
- A `None` or other non-annotation value in an annotation column passes
  through unchanged.
  [Verified: `vars(SampleAndRegionDataFrame)` at HEAD;
  `docs_phase/verify_s1.py`]

**B76. `AnnotationCannotFollowError` when an annotation cannot follow a
move.**
- A geometry operation raises `AnnotationCannotFollowError` (a `ValueError`
  subclass) when an output row leaves its input row's span and the column
  holds an annotation with `can_widen = False`. The check runs before any
  annotation is touched, and the input frame is never modified.
- `expand_regions` with any positive amount and `resize_regions` to a size
  larger than the region refuse. `expand_regions(0, 0)`, `truncate_regions`,
  a shrinking `resize_regions` and `bin_regions_into_windows` never refuse.
- `center_on_summit` keeps the length, so it refuses unless every summit is
  already centred. `center_regions_on_tf_motif` refuses when a recentred
  region leaves its original span.
- The message names the method and the column. The error is picklable, so it
  crosses a process-pool boundary intact.
  [Verified: `docs_phase/verify_s1.py`; pickle round-trip run at HEAD]

**B77. `lift_over` refuses on any positional annotation.**
- `RegionDataFrame.lift_over` raises `AnnotationCannotFollowError` if any
  column holds a positional annotation.
- **Result change:** on `main`, only `SampleAndRegionDataFrame` refused, and
  only for a column named `fragment_array`. A plain `RegionDataFrame` carrying
  an annotation lifted over silently.
- Migration: drop the annotation column, `lift_over`, then re-attach.
  [Verified: `docs_phase/verify_s1.py`; `main`'s `RegionDataFrame.lift_over`
  read with `git show main:fragmentomics_tools/dataframe.py`]

**B78. `set_fragment_array_weights` on a frame with no arrays raises
`ValueError`, not `AssertionError`.** The message names
`attach_fragment_arrays`. (`a73cb81`) [Verified:
`SampleAndRegionDataFrame._check_has_fragment_array` at HEAD]

### Strand handling

**B45. `merge_fragment_arrays` orients one-region groups, and
`make_data_direction_match_strand` is idempotent.**
- With `make_data_direction_match_strand=True` (the default), every member
  on a "+" or "-" region is now oriented, whatever the number of distinct
  regions. Before, orientation ran only when the members spanned more than
  one region, so a one-gene, minus-strand group stayed in genomic order.
  Strandless members are left as they are.
- The one-region result now carries the members' `is_flipped`. It is a
  `RegionFragmentArray` only when all members share one region and one
  `is_flipped` state; otherwise it is a `FragmentArray`.
- `make_data_direction_match_strand()` reverses only a "-" array. An
  oriented minus-strand array (strand "+", `is_flipped=True`) is returned
  unchanged. Before, a second call flipped it back to genomic order, so
  merging an already-oriented member undid its orientation.
- `apply_uniformity_filter` and `apply_uniformity_filter_simple` pass
  `make_data_direction_match_strand=False`: their filter indices are applied
  to each sample's genomic-order array, so the merged array must stay in
  genomic order. Their results do not change.
- `bias_correction/model.py:predict_from_rdf_and_sdf` and
  `bias_correction/data.py:FragmentEndpointsDataset.__init__` also pin
  `make_data_direction_match_strand=False`, for the same reason: their
  downstream code (blacklist masking, the join back to a genomic `rdf`)
  assumes genomic order. Their results do not change.
- To keep genomic order, pass `make_data_direction_match_strand=False`.
  [Verified: `test/fragment_array/test_strand_orientation.py`]
- **Who is affected**: callers that pool one site's fragments across several
  samples into one merged array (the dominant call shape for this function)
  now get minus-strand sites oriented when they pass
  `make_data_direction_match_strand=True` or omit the argument — the two
  halves of a pooled minus-strand v-plot swap. Up to 36 live `.py` files and
  378 notebooks call `merge_fragment_arrays` with `True` or the default.
  Pass `make_data_direction_match_strand=False` to keep the old genomic-order
  result.
- With the flag off, merging members of one region in mixed `is_flipped`
  states now raises `ValueError` instead of silently concatenating two
  coordinate frames (flipped and genomic) into one `FragmentArray`.

**B46.** Moved to New: see `drop_duplicate_fragments(include_strand=False)`,
below.

**B47. `analysis.strand_bias.calc_tss_cov_bias` is correct on minus-strand
genes.**
- A minus-strand `RegionFragmentArray` is now oriented inside the function
  before the downstream slice. Before, on a genomic-order minus-strand array
  the `[length // 2 + offset:]` slice read the gene's upstream side, so
  `sense_cov` and `anti_sense_cov` measured the wrong region.
- No hand swap of strand labels follows orientation: `reverse_strand()`
  already swapped them.
- Duplicate fragments are now dropped in genomic order, before orientation,
  with the strand-blind key (start, stop). Before, orientation came first and
  reversed fragment order, so on an opposite-strand duplicate pair a plus gene
  kept the sense fragment and its mirror minus gene kept the antisense one.
- A plus-strand gene and its mirror-image minus-strand gene now give
  identical results, including on opposite-strand duplicate pairs, from
  genomic-order or already-oriented input.
- New `offset=2000` argument replaces the module global `offset`, which is
  removed. A strandless `RegionFragmentArray` raises `TypeError` (was
  `AssertionError`).
- `make_tss_exp_vs_bias_df` deduplicates each gene's array before it merges
  the genes of an expression bin into one window, and does not deduplicate
  the merged window. Before, fragments of different genes at the same local
  offsets shared a dedup key and collapsed: two identical genes lost half
  their fragments, and genes that differ got wrong scores.
- `make_tss_exp_vs_bias_df` keeps only plus-strand rows (unchanged).
  [Verified: `test/fragment_array/test_strand_orientation.py`]

**B47b. `analysis.strand_bias.calc_gene_cov_bias` is correct on
minus-strand genes.**
- A minus-strand `RegionFragmentArray` is now oriented inside the function,
  and the hand swap of sense and antisense after the fact is removed.
- Before, on a genomic-order minus-strand array, `[offset:]` trimmed the
  gene's 3' end instead of its 5' end. With `offset=0` the old window was
  already correct; with `offset > 0` it was not.
- Duplicate fragments are now dropped in genomic order, before orientation,
  with the strand-blind key (start, stop). Before, orientation came first and
  reversed fragment order, so on an opposite-strand duplicate pair a plus gene
  kept the sense fragment and its mirror minus gene kept the antisense one.
- A plus-strand gene and its mirror-image minus-strand gene now give
  identical results, including on opposite-strand duplicate pairs, from
  genomic-order or already-oriented input.
- A strandless `RegionFragmentArray` raises `TypeError` (was
  `AssertionError`).
  [Verified: `test/fragment_array/test_strand_orientation.py`]

**B47c. `calc_tss_cov_bias` has no `condition` parameter; the library has no
methylation analysis API.**
- The signature is now `calc_tss_cov_bias(fa, *, fl_frac, offset=2000)`.
  `fl_frac` and `offset` are keyword-only, so an old positional call
  `calc_tss_cov_bias(fa, condition, fl_frac)` raises `TypeError` instead of
  binding `condition` to `fl_frac`.
- The `EMSeqMod` branch (keep converted fragments) and the `EMSeqStd` branch
  (swap fragment strand labels) are removed. Before, the
  `EMSeqMod` branch raised `NameError`. `make_tss_exp_vs_bias_df` passed each
  group's *label* as `condition`, so a label named `EMSeqStd` had its sense
  and antisense counts swapped. Every label is now scored the same way.
- Conversion filtering stays in the analysis notebooks. The library does not
  define `make_converted_fa` or `make_single_stranded_mask`. The
  `FragmentArray` count fields (`num_cpgs`, `num_converted_cpgs`,
  `num_cytosines`, `num_converted_cytosines`) are unchanged.
- Callers in `biomarker-projects` (at `5c9237c1`) that reach the library
  function: `projects/ibd_consolidated/tech_dev/strand_asymmetry/lib.py`
  re-exports it (import only, no call), and
  `projects/ibd_consolidated/tech_dev/strand_asymmetry/btd14.round3.ipynb`
  calls `calc_tss_cov_bias(fa, label, fl_bnd)` positionally; the notebook
  has no visible import or definition of that name. That call now raises
  `TypeError`; pass `fl_frac=fl_bnd`. Every other notebook call to
  `calc_tss_cov_bias`, `make_converted_fa` or `make_single_stranded_mask`
  uses a definition local to the notebook and is not affected.
  [Verified: `test/fragment_array/test_strand_orientation.py`]

**B48.** Moved to New: see `build_coverage_counts(positions=...)`, below.

**B49.** Moved to Internal: see `subset_by_fragment_strand` documentation,
below.

### GENCODE loaders and frame helpers

**B50. GENCODE GFF3 loaders return 0-based half-open coordinates, and gene
ends come from the representative transcript.**
`load_gencode_genes_rdf`, `load_tss_rdf` and `load_exons_rdf` read GFF3
(1-based, closed) starts unconverted. All three now read through
`gencode.read_gff3`, which subtracts 1 from `start`; `stop` is unchanged.
- `load_gencode_genes_rdf`: each gene's `tss`/`tes` used to be the most
  common coordinate among de-duplicated 5'/3' UTR rows, ties broken toward
  the smallest coordinate. They now come from the gene's representative
  transcript: the one tagged `MANE_Select`, else the one tagged
  `Ensembl_canonical` (`gencode.representative_transcript_ids`). On + `tss`
  is the transcript start and `tes` its stop; on − the reverse. The gene set
  is still the genes with both a 5' and a 3' UTR row, off chrM/chrY; genes
  in it with neither tag are dropped. On GENCODE v49 basic: 19,354 genes
  become 19,349 (5 dropped, none added); `tss` moves on 13,556 genes
  (70.1%; median shift 360 bp, 10% over 27.9 kb), `tes` on 10,834 (56.0%;
  median 673 bp), and either on 15,784 (81.6%). GAPDH goes from
  6534533-6538315 to 6534516-6538371; ACTB (−) keeps `tss` 5530601 and its
  `tes` moves 5527146 → 5527147. `HematopoieticGeneExpression.load` /
  `load_all` inherit the change.
- `load_tss_rdf`: + windows move 1 bp left; − windows are unchanged. A new
  `representative` column marks the window holding the representative
  transcript's 5' end, the same TSS `load_gencode_genes_rdf` uses.
- `load_exons_rdf`: every exon `start` drops by 1. It carries no TSS and
  does not use the representative transcript.
[Verified: `test/test_gencode_coordinates.py`, 3 failed at `26d42e5`;
`test/test_gencode_representative.py`, 3 failed at `0f5ae2e`; both pass now]
Callers in `biomarker-projects` whose gene, TSS or exon coordinates move
(`git grep`):
`ibd_consolidated/functional_elements/ccres/catlas.py:230` (`load_tss_rdf()`),
`gene_linked_elements_script.py:42`,
`ibd_analysis/immune_signaling/build_immune_signaling_elements.py:158,212,218,370,460`,
`methylation_assay_dev/strand_asymmetry_work/data.py:5`, the notebook
`projects/fragmentomics/DC5/RNA_test.ipynb` (`load_exons_rdf()`,
`HematopoieticGeneExpression.load()`), two `fucntional_element_enrichment`
notebooks, and the archived `ibd_consolidated` notebooks. No code change is
needed in any of them, but results that depend on gene spans or TSS
positions change.

**B51. `HematopoieticGeneExpression.load(gencode_path=...)`; the v39
default is gone.** `load` and `load_all` take `gencode_path`, passed to
`load_gencode_genes_rdf(path=...)`. `DEFAULT_GENCODE_V39_GFF3` is removed: it
named a `/scratch/nboley/...` file that does not exist, and no v39 GFF3 was
found on `/efs/analytics` or in this repo. `load_tss_rdf` and
`load_exons_rdf` now default to `DEFAULT_GENCODE_V49_GFF3`; before, a call
without `gencode_path` raised `FileNotFoundError` -- except in two
`biomarker-projects` scripts, `functional_elements/gene_linked_elements_script.py:152`
and `ibd_analysis/immune_signaling/build_immune_signaling_elements.py:35`,
which monkey-patch `gencode.DEFAULT_GENCODE_V39_GFF3` to a v49 path before
calling. `load_gencode_genes_rdf` no longer reads that name, so the
assignment is now a silent no-op; both scripts still land on a v49 path
(now the default), so results do not change, but the assignment should be
deleted. [Verified: `test_gene_expression_load_uses_gencode_path`; `git grep`
of `biomarker-projects`]

**B55. `load_gencode_gtf`, `build_transcript_bed_from_gencode_gtf` and
`build_bed_line` removed.** `load_gencode_gtf` built `rdf` and dropped it
without a `return`; `build_transcript_bed_from_gencode_gtf` referenced an
undefined `rdf` and an unimported `tqdm`; `build_bed_line` was dead once
`build_transcript_bed_from_gencode_gtf`, its only caller, was removed above.
None of the three had a caller in this repo or in `biomarker-projects`. No
replacement; no migration needed. [Verified: `git grep` of this repo and of
`biomarker-projects`]

**Count: 71 breaking or result-changing entries (B1–B78).** The unused numbers (B52, B53, B54, B56, B57, B58, B59) were reserved by work that landed in parallel, or vacated when an entry moved to New or Internal.

---

## New

- The `df.intervals` accessor on every `pandas.DataFrame`, plain or
  `RegionDataFrame`. `df.intervals.overlaps(b)` is `intervals.overlaps(df, b)`,
  and likewise for `overlap_indices`, `nearest`, `merge` and `cluster`, with
  the same signatures and docstrings. `df.intervals.overlapping(*others,
  **kwargs)` returns the rows of `df` that overlap every frame in `others`;
  `kwargs` go to `overlaps` (`pad`, `same_strand`). Registered on
  `import fragmentomics_tools.intervals` or `fragmentomics_tools.dataframe`.
- `fragmentomics_tools.intervals`: `overlap_indices`, `overlaps`, `nearest`,
  `cluster`, `merge`. Pair results are sorted by `(a_pos, b_pos)` so order is
  stable across processes. `nearest` follows `bedtools closest -d` (0 for
  overlapping, gap + 1 otherwise). `same_strand` never matches `.` with `.`.
  See `docs/architecture/interval_api_design.md` and
  `docs/architecture/bedtools_equivalence.md`.
- `fragmentomics_tools.geometry`: free-function forms of the geometry methods.
  A call on a `SampleAndRegionDataFrame` has the same effect as the method
  (B75).
- `fragmentomics_tools.annotation.PositionalAnnotation`, a `runtime_checkable`
  protocol. `RegionFragmentArray` satisfies it (`can_widen = False`,
  `on_resize`). Every geometry entry point and `lift_over` apply it
  (B75-B77). (`91f5c32`, `d8aa783`) [Verified]
- `fragmentomics_tools.annotation.AnnotationCannotFollowError`, a
  `ValueError` subclass (B76). (`8737d19`, `b3ece21`) [Verified]
- `fragment_array.check_fragments_h5_ref` and `check_ref=` on
  `from_fragments_h5`.
- `RegionDataFrame.concat` and `&` accept a plain DataFrame in any position.
  (`7e54720`)
- **`drop_duplicate_fragments(include_strand=False)`: new optional
  parameter.** The default key is (start, stop), as on `main`.
  `include_strand=True` opts in to keying on (start, stop, fragment strand)
  too, so same-coordinate fragments on opposite strands both survive;
  same-strand duplicates still collapse to one. Arrays without fragment
  strands are unchanged either way.
  `background_model.band_model.preprocess` (with `dedup=True`),
  `background_model.simulator.measure` and `scripts/ctcf/ctcf_pileup_run.py`
  pass `include_strand=False` explicitly, documenting intent.
  `scripts/band_model/count_region_fragments.py` works on raw coordinate
  arrays and keeps its own (start, stop) key.
  [Verified: `test/fragment_array/test_strand_orientation.py`,
  `tests/test_simulator_measure.py`]
- `RegionDataFrame.five_prime_ends()` and `three_prime_ends()`. Each returns
  one-base regions at the strand-aware 5' or 3' end of every row, built with
  `truncate_regions(..., strand_aware=True)`; `.` counts as +.
  `rdf.five_prime_ends().resize_regions(N)` puts the end at oriented index
  `N // 2` on both strands (D14). Replaces
  `rdf.truncate_regions(right_amt=rdf.region_lengths - 1, strand_aware=True)`.
  [Verified: `test/test_strand_ends.py`, N in {1, 2, 15, 16, 32768, 32769}]
- `SampleAndRegionDataFrame.map_fragment_arrays(fn, n_workers=...)`. Returns a
  new frame with `fn(fa) -> fa` applied to every attached fragment array, in
  worker processes, like `fragment_array_callback` at load time. The input
  frame is not modified. `load_fragment_arrays` and `attach_fragment_arrays`
  now have docstrings that describe `fragment_array_callback` and how
  `frag_h5` paths are opened. [Verified:
  `test/fragment_array/test_map_fragment_arrays.py`]
- `SampleDataFrame.from_tsv(path, sample_ids=None)`. Reads a tab-separated
  sample sheet with `sample_id` and one of `frag_h5` or `h5_path` (renamed to
  `frag_h5`, the layout of the lupus frag-h5 sheet). Other columns are kept,
  in the file's column order; `sample_id` is read as a string, and a
  missing/NA/duplicate `sample_id` raises. `sample_ids` selects and orders
  rows, raises `KeyError` on an unknown id, and rejects a bare string or
  duplicate ids. The `SampleDataFrame` docstring now says that `frag_h5`
  paths are opened once per worker process by `load_fragment_arrays`.
  [Verified: `test/test_sdf_from_tsv.py`]
- **`FragmentArray.build_coverage_counts(positions=None)`: new optional
  parameter.** It selects which of `"first"`, `"last"` and `"midpoint"`
  arrays to build; the default builds all three. An unknown name or an
  empty selection raises `ValueError`; a bare `str` raises `TypeError`.
  The return value is a Series with a `(strand, fl_band, position)`
  `MultiIndex`. [Verified: signature at HEAD and on `main`;
  `test/fragment_array/test_strand_orientation.py`]

## Known limits (not fixed in 2.0.0)

- `combine_first` on two frames with different refs silently takes the left
  frame's ref; `update` copies coordinates across refs with no error; a
  `pd.concat` whose first object is a plain DataFrame does not raise. [Verified]
- Deferred to after 2.0.0: annotation-source helpers (`attach_columns`,
  `attach_prefixed`, a `get_pfm` stack-reduce), the `joblib` →
  `parallel_apply` consolidation, a `combine_first` cross-ref fix, profiling
  `subset_by_region`.

## Internal

- `subset_by_fragment_strand` returns one array, the fragments on the given
  strand; its docstring and `API_DOCUMENTATION.md` said two. Behaviour is
  unchanged. [Verified: docstring at HEAD]
- The relabelled `hg19` real-data test dataset was retired; the frozen SRDF
  manifest went from 919 to 911 rows (`60d4640`).
- New test target `make test-equivalence` (bedtools differential; fails if
  `bedtools` is absent). `make test-realdata` now also runs
  `test_interval_real_data.py`. New frozen fixtures
  `test/fixtures/interval_manifest.tsv` and
  `test/fixtures/srdf_differential_manifest.tsv`. [Verified against both
  Makefiles]
