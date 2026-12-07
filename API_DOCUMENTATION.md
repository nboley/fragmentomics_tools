# fragmentomics_tools API Documentation

## Table of Contents

- [Region & Fragment](#region-&-fragment)
- [Core DataFrames](#core-dataframes)
- [Interval Algebra & Geometry](#interval-algebra-&-geometry)
- [Fragment Arrays](#fragment-arrays)
- [Plotting](#plotting)
- [Public Data Resources](#public-data-resources)

---

## Region & Fragment

### region.py

#### `OutOfBoundsError`

**Location**: region.py

#### `ChromOrdering`

**Location**: region.py

#### `Region`

**Location**: region.py

**Methods**:

- `__contains__(self, other)`
  - Tests whether one region is a subregion of another
- `__eq__(self, other)`
  - >>> Region('chr1', 1, 2) == Region('chr1', 1, 2)
- `__gt__(self, other)`
  - >>> Region('chr1', 200, 300) > Region('chr1', 100, 200)
- `__hash__(self)`
- `__lt__(self, other)`
  - >>> Region('chr1', 100, 200) < Region('chr1', 200, 300)
- `__ne__(self, other)`
  - >>> Region('chr1', 100, 200) != Region('chr1', 100, 201)
- `__post_init__(self)`
  - >>> Region('chr2', 1, 2)
- `__repr__(self)`
- `__str__(self)`
- `cmp(self, region, chrom_ordering)`
  - If regions intersect, return 0
- `convert_region(self, unique_liftoverer: RegionLiftOver)`
  - Returns a copy of converted into the new reference.
- `five_prime_resize(self, new_length)`
- `five_prime_shift(self, offset: int)`
  - Shift the five prime end of region 'offset' basepairs towards the three prime end.
- `flip_strand(self)`
- `from_region_str(cls, region_str, ref: str, data)`
- `get_coverage_array(self, regions)`
  - Gets a coverage array of the number of pileup intersections with the regions in regions.
- `get_one_hot_encoded_sequence(self, reference_fasta, reverse_complement_sequence_if_minus_strand: bool)`
  - get the sequence of a region from a fasta file
- `get_resize_start(start: int, current_size: int, new_size: int, strand)`
- `get_resize_starts(start, current_size, new_size, strand)`
- `get_sequence(self, reference_fasta)`
  - get the sequence of a region from a fasta file
- `intersect(self, other: Region)`
  - Return the overlapping Region, or None if they do not overlap.
  - Raises `ValueError` if the refs differ; the result keeps the operands' `ref`.
- `intersects(self, other: Region)`
  - >>> x = Region('chr1', 10, 20)
- `is_minus_strand(self)`
  - Return True if the strand is set and it is -
- `is_subregion(self, other: Region)`
  - Returns True if other is contained within self.
- `left_resize(self, new_length)`
- `left_shift(self, offset: int)`
- `length(self)`
- `midpoint(self)`
  - The genomic base at oriented 5'->3' index `length // 2`. Strand-aware: on the minus strand it is `stop - 1 - length // 2`, one base lower than `start + length // 2` for even lengths.
- `name(self)`
- `parse_region_str(s)`
  - Parses a string into chrom, start, stop, strand
- `random(cls, length, assembly, chroms, strand)`
  - :param length: length of the region
- `resize(self, new_size, truncate_when_out_of_bounds)`
  - You can think about resizing as an iterative process
- `right_resize(self, new_length)`
- `right_shift(self, offset: int)`
- `shift(self, n)`
  - Shifts a region by n bases.  Use a negative to shift upstream, positive to shift it downstream
- `strand_is_set(self)`
  - Return true if the strand is set to something, also verify it is valid.
- `three_prime_resize(self, new_length)`
- `three_prime_shift(self, offset: int)`
  - Shift the three prime end of region 'offset' basepairs in the three prime direction.
- `truncate(left_amt, right_amt)`
  - Raises `ValueError` if either amount is negative.

### fragment.py

#### `ClassPropertyDescriptor`

**Location**: fragment.py

**Description**: used by classproperty() to make @classproperty decorator

**Methods**:

- `__get__(self, obj, klass)`
- `__init__(self, fget, fset)`
- `__set__(self, obj, value)`
- `setter(self, func)`

#### `Fragment`

**Location**: fragment.py

**Methods**:

- `__eq__(self, other)`
- `__init__(self, chrom: str, start: int, stop: int, mapq1, mapq2, gc, strand, cell_barcode, num_cpgs, num_meth_cpgs)`
- `__repr__(self)`
- `field_names(cls)`
- `field_types(cls)`
- `from_bed12_parts(cls, parts)`
- `from_line(cls, line)`
- `from_line_parts(cls, parts)`
- `length(self)`
- `length_and_midpoint_to_start_and_stop(length, midpoint)`
  - Converts length and midpoint representation to start and stop representation.  Note that there is a
- `mapq12_min(self)`
  - Returns the minimum of self.mapq1 and self.mapq2 ignoring None values
- `mapq_gte(self, threshold)`
  - >>> Fragment('chr1', 0, 1, mapq1=9).mapq_gte(10)
- `midpoint(self)`
- `replace(self)`
- `tlen(self)`
- `to_line(self)`

### contig.py

#### `ReferenceInferenceError`

**Location**: contig.py

#### `ChromOrdering`

**Location**: contig.py

## Core DataFrames

### dataframe.py

**Reference rule**: operations between objects with different refs are not allowed, and only `lift_over` changes the ref. `pd.concat`, `merge`, `join`, `pd.merge`, `RegionDataFrame.concat` and `&` raise `ValueError` across refs. A plain DataFrame carries no ref and never conflicts. Known gaps: `combine_first` silently takes the left frame's ref, and a `pd.concat` whose first object is a plain DataFrame does not raise. See the `RegionDataFrame` class docstring.

#### `DataFrameBase`

**Location**: dataframe.py

**Methods**:

- `__init__(self, data)`
- `_constructor(self)`
- `_parallel_apply(self, fn, n_workers, verbose)`
- `_repr_html_(self)`
- `df(self)`
  - Cast to a normal pandas dataframe
- `parallel_apply(self, fn, n_workers, verbose)`
  - Apply `fn` to each row across worker processes.
- `reorder_columns(self)`
  - No-op by design: the base class has no privileged columns.

#### `RegionDataFrame`

**Location**: dataframe.py

**Description**: A DataFrame of genomic regions on one reference, `ref`. The geometry methods delegate to `geometry.py` and keep `ref`.

**Methods**:

- `__and__(self, other)`
  - Concatenate two frames. Raises `ValueError` if both carry a ref and the refs differ; a plain DataFrame is accepted.
- `__finalize__(self, other, method, **kwargs)`
  - Refuse a `pd.concat` that combines different refs. `merge` and `join` build their result through concat, so they raise too.
- `__init__(self, data)`
- `_resize_region_boundaries(self, left: int, right: int, strand_aware: bool, discard_invalid_resizes: bool)`
  - With a positional annotation attached (e.g. fragment arrays), applies `on_resize` to each row, or raises `AnnotationCannotFollowError` if a row would move outside its original span.
- `attach_blacklist_regions(self, bed_fname)`
  - Attach a list of overlapping blacklist regions to each row. Always returns a new frame.
- `attach_sequence(self, fasta_path, *, one_hot, rebuild, **kwargs)`
  - Join `get_sequence`'s result onto the frame. `one_hot=True` attaches
    `one_hot_encoded_sequence` instead of `sequence`; `rebuild=True` replaces
    an existing column rather than skipping the attach. Other keyword
    arguments go to `get_sequence`.
- `bed_df(self)`
  - BED6 columns `contig`, `start`, `stop`, `name`, `score`, `strand`. `name` and `score` come from the frame's own columns when present, else `.` and `0`; a missing strand is `.`. No other column is included, so an SRDF drops `sample_id` and `frag_h5`.
- `bin_regions_into_windows(self, window_size, stride)`
  - Tile fixed-width windows across each region, inside it. There is no `mode`. Raises `ValueError` unless every region length is a multiple of `stride` and at least `window_size`; trim first with `resize_regions(stride * (region_lengths // stride))`. With a positional annotation attached, applies `on_resize` to each window; this never refuses, because every window lies inside its parent.
- `center_on_summit(self)`
  - Move each region, keeping its length, so it is centred on its summit. Strand-aware: the summit lands at 5'->3' index `L // 2` on every strand. With a positional annotation attached, a same-length move stays inside its own span only when it moves nothing, so this raises `AnnotationCannotFollowError` for any summit that is not already centred; a frame whose summits are already centred is a no-op and never refuses.
- `center_regions_on_tf_motif(self, target_tfs, target_len: int, tf_search_width, num_workers: int, batch_size: int, cuda: bool, verify_motif_scores: bool, unique_regions: bool, shuffle_tf_motif: bool, default_jaspar: bool, shuffle_tf_seed: int, quiet: bool, ref_path, pfms)`
  - Add TF related columns and set start/stop to be the start/stop of the tf. Each region in the output will be
    `target_len` long. With a positional annotation attached, raises `AnnotationCannotFollowError` if the recentred region falls outside its original row's span.
- `concat(rdfs)`
  - Concatenate in order; the result takes the type and ref of the first ref-carrying object. Plain DataFrames may sit anywhere. Raises `ValueError` across refs.
- `equals_rdf(self, other)`
  - Checks if two region dataframes have identical regions, in the same order.
    Not `__eq__`, which must stay pandas element-wise `==`.
- `expand_regions(left_amt: int, right_amt: int, strand_aware: bool, discard_invalid_resizes: bool)`
  - Raises `ValueError` on a negative amount. `expand_regions(0, 0)` is a no-op. With a positional annotation attached, raises `AnnotationCannotFollowError` if any row would actually widen (any positive amount, since widening always leaves the row's original span).
- `five_prime_ends(self)`
  - One-base regions at each row's strand-aware 5' end (`.` counts as +). Chain `resize_regions(N)` to put the end at oriented index `N // 2` on both strands.
- `from_bed(cls, in_bed_file, ref)`
  - Convenience function to load from a bed file.
- `from_beds_merged(cls, in_bed_files, ref, chroms)`
  - Read one or more BED files, concatenate and merge with `intervals.merge`. The result has `contig`, `start`, `stop` (and `strand` "."), even for a single file.
- `from_regions(cls, regions, ref: str)`
  - Create a RegionDataFrame from a set of regions
- `get_fasta_path(self)`
- `get_pfm(self, fasta_path, reverse_complement_sequence_if_minus_strand, verbose)`
  - Stack the one-hot sequences of all regions into a `motif.Pfm`.
- `get_sequence(self, fasta_path, one_hot, reverse_complement_sequence_if_minus_strand, left_pad, right_pad, verbose)`
  - One sequence per region, optionally with flanking context. `one_hot=True`
    returns a 4 x length int8 one-hot array per region instead of bytes.
- `iter_regions(self)`
- `lift_over(self, new_ref, transfer_columns, remove_non_liftoverable_regions)`
  - Lifts over RegionDataFrame to a new reference. The only operation that changes `ref`. Raises `AnnotationCannotFollowError` if any column holds a positional annotation (e.g. fragment arrays): its values were built against the current reference. Detach, lift, then re-attach against the new reference.
- `nrow(self)`
- `region_lengths(self)`
- `reorder_columns(self)`
  - Return a frame with `contig`, `start`, `stop` first.
- `resize_regions(self, new_size, discard_invalid_resizes: bool, discard_buffer_bp: int)`
  - Strand-aware centred resize. `new_size` is a scalar or one entry per row; a Series must carry the frame's exact index. Raises `ValueError` on `new_size < 1`, a wrong-length sequence, or a misaligned Series. With a positional annotation attached, raises `AnnotationCannotFollowError` if any row's `new_size` is larger than its current length.
- `save_as_bed(self, path)`
  - Write `bed_df` as tab-separated BED6, no header. `from_bed` and `bedtools` read the strand back.
- `sort(self, inplace)`
  - Sorts dataframe by contig, start, and stop
- `split_on_column(self, column_name, value_groups)`
- `split_on_contig(self, contig_groups)`
- `three_prime_ends(self)`
  - One-base regions at each row's strand-aware 3' end (`.` counts as +).
- `truncate_regions(left_amt: int, right_amt: int, strand_aware: bool, discard_invalid_resizes: bool)`
  - Raises `ValueError` on a negative amount, or when a truncation would consume a whole region. With a positional annotation attached, applies `on_resize` to narrow it onto the new span; narrowing never refuses.
- `unique_regions(self, by, best_by, ascending_best: bool)`
  - Remove

#### `SampleAndRegionDataFrame`

**Location**: dataframe.py

**Description**: A `RegionDataFrame` with `sample_id` and `frag_h5` columns and, once attached, a `fragment_array` column. It has no geometry overrides of its own: `fragment_array` is discovered by the same structural protocol as any other positional annotation (see `annotation.py` below), on every `RegionDataFrame` geometry entry point and on `lift_over`. Calling the `geometry` free function directly has the same effect as calling the method.

**Methods**:

- `_check_has_fragment_array(self)`
- `attach_fragment_arrays(self, *args, rebuild_fragment_arrays, **kwargs)`
  - Set the `fragment_array` column from `load_fragment_arrays`, which takes the same arguments. A no-op if the column exists, unless `rebuild_fragment_arrays=True`.
- `close_handles(self)`
  - Close all live HDF5 handles and replace them with file paths.
- `detach_h5(self)`
  - Replace live FragmentsH5 handles with their file paths.
- `filter_outlier_counts(self, min_frags, num_sd, return_stat_columns)`
- `get_sample_count_bounds(self, num_sd)`
- `has_fragment_array(self)`
- `init_from_rdf_and_sdf(cls, rdf, sdf)`
- `load_fragment_arrays(self, n_workers, verbose, max_frag_len: int, generate_weights_callback, fragment_array_callback, fetch_array_kwargs: dict, min_mapq: int)`
  - One `RegionFragmentArray` per row, read from the row's `frag_h5` (a path, opened once per worker process, or a live handle, left open). `fragment_array_callback(fa) -> fa` runs on each array in the worker after loading. Checks each fragments h5's contig lengths against the frame's `ref`, once per h5 per process, and raises `ValueError` on a mismatch.
- `map_fragment_arrays(self, fn, n_workers, verbose)`
  - Return a new frame with `fn(fa) -> fa` applied to every attached fragment array in worker processes. `fn` must not modify its argument. Raises `ValueError` if no arrays are attached, or if `fn` returns anything other than a fragment array. An empty frame returns an empty copy.
- `reorder_columns(self)`
  - Return a frame with `contig`, `start`, `stop`, `sample_id`, `frag_h5` and (if present) `fragment_array` first.
- `set_fragment_array_weights(self, weight_fn, n_workers, verbose)`
  - Apply a weight callback to all fragment arrays in place.

#### `FlDist`

**Location**: fldist.py (import it from `fragmentomics_tools.fldist`; `fragmentomics_tools.dataframe` no longer exports it)

**Methods**:

- `__init__(self, fl_df)`
- `init_from_sdf(cls, sdf)`
- `plot(self, figsize, legend, max_frag_len, include_reference)`
- `subset_by_sample_ids(self, sample_ids)`

#### `SampleDataFrame`

**Location**: dataframe.py

**Description**: One row per sample: `sample_id`, `frag_h5` and any metadata. `frag_h5` holds fragments-h5 paths (or live handles); `load_fragment_arrays` opens each path once per worker process.

**Methods**:

- `from_tsv(cls, path, sample_ids)`
  - Read a sample sheet with `sample_id` and one of `frag_h5` or `h5_path` (renamed to `frag_h5`), keeping the file's column order. Raises `ValueError` on a missing/NA or duplicate `sample_id`. `sample_ids` selects and orders rows, raises `KeyError` on an unknown id, and must be a list without duplicates, not a bare string.

- `close_handles(self)`
  - Close all live HDF5 handles and replace them with file paths.
- `detach_h5(self)`
  - Replace live FragmentsH5 handles with their file paths.

## Interval Algebra & Geometry

### intervals.py

Five free functions over `RegionDataFrame`, backed by `bioframe`. Every two-frame function raises `ValueError` if the refs differ. `a_pos`/`b_pos` are 0-based row positions, so `a.iloc[result.a_pos]` is unambiguous even with duplicate index labels. See `docs/architecture/interval_api_design.md` and `docs/architecture/bedtools_equivalence.md`.

**Functions**:

- `overlap_indices(a, b, *, how, pad, min_frac_a, min_frac_b, reciprocal, same_strand)`
  - Return `(a_pos, b_pos, overlap_bases)` for overlapping pairs. `how` is one of `inner`, `left`, `right`, `outer`, `anti`.
- `overlaps(a, b, *, pad, same_strand)`
  - Boolean mask: which rows of *a* overlap at least one row in *b*.
- `nearest(a, b, *, k, ignore_overlaps, direction, same_strand)`
  - For each row in *a*, find the *k* nearest rows in *b*. Returns `a_pos`, `b_pos`, `distance` (`bedtools closest -d` convention).
- `cluster(a, b, *, min_dist, same_strand)`
  - Label connected components among overlapping intervals. Returns `Series[int]` aligned to *a*; nullable `Int64` when `same_strand=True`.
- `merge(a, *, min_dist, same_strand)`
  - Merge overlapping (or within-distance) intervals.

### The `.intervals` accessor

Registered on every `pandas.DataFrame` (plain or `RegionDataFrame`) when `fragmentomics_tools.intervals` or `fragmentomics_tools.dataframe` is imported. Each bound method calls the free function with the frame as its first argument; `help()` shows the free function's signature and docstring.

**Methods**:

- `df.intervals.overlap_indices(b, *, how, pad, min_frac_a, min_frac_b, reciprocal, same_strand)`
- `df.intervals.overlaps(b, *, pad, same_strand)`
- `df.intervals.nearest(b, *, k, ignore_overlaps, direction, same_strand)`
- `df.intervals.cluster(b, *, min_dist, same_strand)`
- `df.intervals.merge(*, min_dist, same_strand)`
- `df.intervals.overlapping(*others, **kwargs)`
  - The rows of `df` that overlap every frame in `others`, once each, with `df`'s type, columns, index and row order. Rows are whole, not clipped (not `bedtools intersect`). `kwargs` go to `overlaps`. With no `others`, a copy of `df`.

### geometry.py

Free functions behind the `RegionDataFrame` geometry methods; the methods call these directly, so a call here on a `SampleAndRegionDataFrame` has the same effect as the method: every decorated function runs one path (`discover -> snapshot -> compute -> containment check -> refuse -> hook`). It discovers any attached positional annotation (e.g. fragment arrays) and applies `on_resize` to each row. If the transform moves a row outside its original span, it raises `AnnotationCannotFollowError` before any annotation is touched. The input frame is never modified.

**Functions**:

- `bin_regions_into_windows(rdf, window_size, stride)`
  - Tile fixed-width windows across each region, inside it.
- `center_on_summit(rdf)`
  - Move each region, keeping its length `L`, so it is centred on its summit.
- `expand_regions(rdf, /, left_amt: int, right_amt: int, strand_aware: bool, discard_invalid_resizes: bool)`
  - Grow each region by `left_amt` and `right_amt`.
- `region_lengths(rdf)`
- `resize_regions(rdf, new_size, discard_invalid_resizes: bool, discard_buffer_bp: int)`
- `truncate_regions(rdf, /, left_amt: int, right_amt: int, strand_aware: bool, discard_invalid_resizes: bool)`
  - Shrink each region by `left_amt` and `right_amt`.
- `windowed_range(start, stop, window_size)`

### annotation.py

#### `PositionalAnnotation`

**Location**: annotation.py

**Description**: A `runtime_checkable` Protocol for a per-row annotation that must follow its row's region when it moves. `RegionFragmentArray` satisfies it structurally. Every entry point in `geometry.py`, plus the `RegionDataFrame`/`SampleAndRegionDataFrame` methods and `lift_over`, applies it: they discover the columns holding an annotation and either run `on_resize` on each row or refuse, before any annotation is touched, with `AnnotationCannotFollowError`.

**Members**:

- `can_widen: ClassVar[bool]`
  - False (the default) means the annotation can only narrow onto a sub-region of its current one; a transform that would move a row outside its parent's span raises `AnnotationCannotFollowError`.
- `on_resize(self, region: Region)`
  - Return this annotation transformed onto `region`.

#### `AnnotationCannotFollowError`

**Location**: annotation.py

**Description**: A `ValueError` subclass raised before any annotation is transformed, when a geometry operation (or `lift_over`) would move a row where its positional annotation (e.g. a fragment array) cannot go. Names the column and the method; picklable, so it survives a `parallel_apply`/`ProcessPoolExecutor` worker.

## Fragment Arrays

### fragment_array.py

#### `SparseIntVector`

**Location**: fragment_array.py

**Methods**:

- `__add__(self, other)`
- `__init__(self, coords, data, length, check)`
- `__radd__(self, other)`
- `__repr__(self)`
- `__str__(self)`
- `sum(ars)`
- `todense(self)`

#### `FragmentDoesNotIntersect`

**Location**: fragment_array.py

#### `InvalidCoordinates`

**Location**: fragment_array.py

#### `FragmentArray`

**Location**: fragment_array.py

**Description**: A FragmentArray is a collection of fragments stored in a spare-array-like coordinate format.  The
fragment coordinates (starts_0 and stops_0) are the coordinates relative to the region start and region end.

It is distinct from a FragmentMatrix because a FragmentMatrix stores midpoints/lengths, and has the limitation of
filtering out fragments which intersect a region, but who's midpoints are out of bounds.

>>> fa = FragmentArray(starts_0=[-1,2,3], stops_0=[3,4,5], length=5, max_frag_len=10)
>>> fa.starts_0
array([-1,  2,  3], dtype=int32)
>>> fa.stops_0
array([3, 4, 5], dtype=int32)

Counts of number of fragment starts over this region. Out of bounds starts are not counted.
>>> fa.first_covered_base_counts
array([0., 0., 1., 1., 0.])

Counts of the number of fragment ends over this region (ends are stops-1).  Out of bounds ends are not counted.
Note that this is generally more useful than fa.stop_counts, since the "end" is the specific position the fragment
ends.
>>> fa.last_covered_base_counts
array([0., 0., 1., 1., 1.])

You can add two FragmentArrays from identical regions (example, same region over two different BAMs)
>>> fa2 = FragmentArray(starts_0=[3,4,4], stops_0=[6,7,8], length=5, max_frag_len=10)
>>> fa + fa2
FragmentArray(n_frags=6, length=5, starts_0=[-1, 2, 3, 3, 4, 4], stops_0=[3, 4, 5, 6, 7, 8], strand=None, weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], num_cpgs=[0, 0, 0, 0, 0, 0], num_converted_cpgs=[0, 0, 0, 0, 0, 0], num_cytosines=[0, 0, 0, 0, 0, 0], num_converted_cytosines=[0, 0, 0, 0, 0, 0], max_frag_len=10)

You can add two FragmentArrays over different regions as long as the region lengths are the same.  It
produces a fragment array with a "Pseudo-Region" (a region with "NA" for its chromosome, and a start of 0)
>>> fa2 = FragmentArray(starts_0=[-1,2,3], stops_0=[3,4,5], length=5, max_frag_len=10)
>>> fa + fa2
FragmentArray(n_frags=6, length=5, starts_0=[-1, 2, 3, -1, 2, 3], stops_0=[3, 4, 5, 3, 4, 5], strand=None, weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], num_cpgs=[0, 0, 0, 0, 0, 0], num_converted_cpgs=[0, 0, 0, 0, 0, 0], num_cytosines=[0, 0, 0, 0, 0, 0], num_converted_cytosines=[0, 0, 0, 0, 0, 0], max_frag_len=10)

**Methods**:

- `__add__(self, other)`
  - Adds two FragmentArrays together.  Both FragmentArrays must have the same region length.
- `__eq__(self, other: FragmentArray)`
  - >>> fa1 = FragmentArray([-1,2,3], [3,4,500], 100, 511)
- `__init__(self, starts_0, stops_0, length: int, max_frag_len: int, validate_data: bool, fragment_strands, weights, num_cpgs, num_converted_cpgs, num_cytosines, num_converted_cytosines, is_flipped: bool, gc)`
  - A FragmentArray is a collection of fragments stored in a spare-array-like coordinate format.  The
- `__radd__(self, other)`
- `__repr__(self)`
- `__str__(self)`
- `_get_coverage_index(strands, fl_bands, positions)`
  - Return a cached MultiIndex for the given strand/fl_band/position combination.
- `_get_covered_base_array(self, positions_attr, weights_attr, return_sparse)`
- `_ones_if_none(self, _x)`
- `_replace(self, validate_data: bool)`
  - Reinitalize self, potentially replacing input args with entries from **kwargs
- `_resize(self, new_size: int)`
- `_shift_boundaries(left, right, validate_data)`
  - Modify the length of self.region without changin fragments.
- `_subset_or_mask(self, mask, validate_data)`
  - Keep fragments that satisfy mask.
- `_zeros_if_none(self, _x)`
- `arr(self)`
- `assign_weights(self, weights)`
  - Assign per-fragment weights with a length check.
- `build_coverage_counts(self, fl_bands, split_strand, return_sparse, positions)`
  - Series named `coverage`, `MultiIndex` `(strand, fl_band, position)`: one per-base count array per fragment strand (`"+"`, `"-"`; `"."` when `split_strand=False`), half-open fl band and position (`"first"`, `"last"`, `"midpoint"`). `positions` builds only the named positions; default all three.
- `dense_array(self)`
  - Returns a dense array who's axes are fragment_length/midpoint over the region
- `downsampled(self, n, random_state)`
  - :param n: number of fragments to keep
- `downsampled_frag_lens(self, frag_len_acceptance_prbs)`
  - Downsample self where the acceptance probability for a fragment is taken from frag_len_acceptance_prbs.
- `drop_duplicate_fragments(self, include_strand=False)`
  - Keep one fragment per distinct (start, stop); strand is also part of the key when `include_strand=True` and the array has fragment strands, so same-coordinate fragments on opposite strands both survive. Pass `include_strand=True` for strand-asymmetry work.
- `first_covered_base_counts(self)`
- `first_covered_bases_0(self)`
- `frag_str(frags)`
  - Dump out a pretty formatted string for a fragment position array.
- `fragment_lengths(self)`
- `fragment_matrix(self)`
- `from_frag_length_midpoint_dense_array(cls, dense_array)`
  - Converts a dense array of frag_length/midpoint to start/stop sparse array coordinates,
- `get_first_covered_base_array(self, return_sparse)`
  - 1d array of fragment start counts at each position that intersect self.region
- `get_fragment_coverage_array(self)`
  - Get a vector of fragment pileup coverage
- `get_last_covered_base_array(self, return_sparse)`
  - 1d array of fragment end counts at each position that intersect the region
- `get_midpoint_coverage_array(self, return_sparse)`
- `jitter(self, jitter_value: int, output_length: int)`
- `last_covered_base_counts(self)`
- `last_covered_bases_0(self)`
- `left_resize(self, new_length)`
  - Resize self to new_length by modifying self.start
- `lengths(self)`
- `make_tracks(self, vplot_sum_pool_by, vplot_label: str, vplot_cmap: str, binding_site_data, coverage_smoothing_window, show_coverage: bool)`
  - Creates a Tracks instance for plotting this FragmentMatrix
- `mask(self, mask, validate_data)`
- `midpoint_0(self)`
- `midpoint_covered_base_counts(self)`
- `midpoints_0(self)`
- `n_fragments(self)`
- `n_frags(self)`
- `new_starts_stops_mask_for_resize(self, new_size: int)`
- `plot(self)`
- `plot_region(self)`
  - The Region instance to use for plotting
- `reset_weights(self)`
  - Reset all per-fragment weights to one (the identity weight).
- `resize(self, new_size: int)`
- `resize_offset(self, new_size: int, region)`
  - Return the integer offset for fragment starts/ends when asking for
- `reverse_strand(self)`
  - Copy with the data order reversed, fragment coordinates reflected and every fragment strand label swapped ("+" <-> "-"). `is_flipped` toggles.
- `right_resize(self, new_length)`
  - Resize self to new_length by modifying self.stop
- `sample_with_replacement(self, n)`
- `shape(self)`
- `shift_and_zero_pad(self, shift_amt)`
  - Shift all fragments by shift_amt and then remove all fragments that don't overlap self.
- `sorted_copy(self)`
  - Return a copy sorted by start, stop, fragment strand, the methylation counts and, last, weight. `self` is not modified.
- `split_into_k_nonoverlapping_fas(self, sample_size, k)`
  - Split into 'k' fragment arrays with 'sample_size' distinct fragments in each.
- `split_into_nonoverlapping_fas(self, sample_sizes, seed)`
  - Split into fragment arrays with 'sample_size' distinct fragments in each.
- `subset(self, indices, validate_data)`
  - Return a subset of self for the fragmnets in indices.
- `subset_by_fragment_strand(self, strand)`
  - Return one array holding only the fragments on `strand` ("+" or "-"). Raises `ValueError` if the array has no fragment strands.
- `subset_fragment_lengths(self, min_frag_len, max_frag_len)`
- `truncate(left_amt, right_amt)`
  - Make self smaller by left_amt and/or right_amt. Raises `ValueError` if either amount is negative.
- `valid_idxs(starts_0, stops_0, length: int)`
  - Returns a boolean array to filter out fragments that do not overlap a desired length
- `vplot(self, sum_pool_by, title)`
- `zero_pad(self, left_amt, right_amt)`

#### `RegionFragmentArray`

**Location**: fragment_array.py

**Description**: A `FragmentArray` tied to a `Region`. Satisfies `annotation.PositionalAnnotation` structurally.

**Class attributes**:

- `can_widen = False`
  - `subset_by_region` can only narrow; widening needs the fragments h5.

**Methods**:

- `__add__(self, other)`
  - Adds two FragmentArrays together.  Both FragmentArrays must have the same region length.
- `__eq__(self, other: RegionFragmentArray)`
  - >>> fa1 = RegionFragmentArray([-1,2,3], [3,4,500], Region('chr1', 0, 100), 511)
- `__init__(self, starts_0, stops_0, region: Region, max_frag_len: int, validate_data: bool, fragment_strands, weights, num_cpgs, num_converted_cpgs, num_cytosines, num_converted_cytosines, is_flipped: bool, gc)`
- `__str__(self)`
- `_shift_boundaries(left, right, validate_data)`
  - Modify the length of self.region without changin fragments.
- `chrom(self)`
- `five_prime_resize(self, new_length)`
  - Resize self by modifying the five prime end.
- `fragment_matrix(self)`
- `from_frag_length_midpoint_dense_array(cls, dense_array, region)`
- `from_fragments_h5(cls, in_fragments_h5, region: Region, max_frag_len: int, generate_weights_callback, fetch_array_kwargs: dict, min_mapq: int, return_gc: bool, check_ref: bool)`
  - Load the fragments overlapping `region`, in genomic order (`is_flipped=False`, whatever the region's strand). With `check_ref=True` (the default) it raises `ValueError` if the h5's contig length for `region.chrom` differs from `region.ref`'s.
- `init_from_fragment_array(cls, fa: FragmentArray, region: Region)`
  - Convenience function to add a region toa  base fragmnet array
- `is_minus_strand(self)`
- `make_data_direction_match_strand(self)`
  - Orient 5' -> 3' along the region's strand: a "-" array goes through `reverse_strand()`, which also swaps every fragment strand label and relabels the region "+". After orientation, fragment strand "+" means sense to the region. Idempotent. Raises `TypeError` on a strandless region.
- `mask_overlapping_fragments(self, mask_regions, expansion)`
- `midpoint(self)`
- `midpoint_0(self)`
  - Index, in this array's own data order, of the site (`region.midpoint` before any flip). Correct on flipped arrays: an oriented minus-strand site sits at `length // 2`.
- `midpoints(self)`
- `on_resize(self, region)`
  - `PositionalAnnotation` hook: this array subset onto `region`.
- `plot_region(self)`
  - The Region instance to use for plotting
- `resize(self, new_size: int)`
- `resize_offset(self, new_size: int)`
  - Return the offset for fragment starts/ends when asking for a resize of this region
- `reverse_strand(self)`
  - Copy read off the opposite strand: data order reversed, fragment coordinates reflected, every fragment strand label swapped ("+" <-> "-"), region strand flipped. `is_flipped` toggles.
- `shift_and_zero_pad(self, shift_amt)`
- `start(self)`
- `starts(self)`
- `stop(self)`
- `stops(self)`
- `strand(self)`
- `subset_by_region(self, subregion)`
  - Raises `ValueError` if `is_flipped=True` (subset first, then orient), or if `subregion` is not within `self.region`.
  - A strandless array takes `subregion`'s strand (metadata only; the data is not reversed). A `+`/`-` mismatch raises `ValueError`.
- `three_prime_resize(self, new_length)`
  - Resize self by modifying the three prime end.

#### Module functions

- `merge_fragment_arrays(ars, make_data_direction_match_strand, force_fragment_array)`
  - Concatenate the fragments of equal-length arrays. With `make_data_direction_match_strand=True` (default), every "+"/"-" member is oriented first, whatever the region count; already-oriented members are not flipped again. Returns a `RegionFragmentArray` when all members share one region and one `is_flipped` state.
- `check_fragments_h5_ref(fragments_h5, ref, contigs)`
  - Raise `ValueError` if `fragments_h5` was aligned to another ref. Compares the h5's recorded contig lengths with `CONTIG_LENGTHS[ref]`; `ref="NA"` is not checked.

### fragment_matrix.py

#### `FragmentMatrix`

**Location**: fragment_matrix.py

**Methods**:

- `__add__(self, other)`
- `__post_init__(self)`
- `__radd__(self, other)`
- `dense_array(self)`
- `from_fragment_matrices(fragment_matrices)`
- `get_coverage_density(self, pseudo_count)`
- `get_fragment_length_density(self, pseudo_count)`
- `reverse_sum_pooled(self, sum_pool_by, preserve_sum: bool)`
  - Upscale the array.
- `smooth_by_sum_pool(self, sum_pool_by, preserve_sum: bool)`
- `sum_pooled(self, sum_pool_by)`
- `todense(self)`
  - Return a fragment matrix array.

#### `RegionFragmentMatrix`

**Location**: fragment_matrix.py

**Methods**:

- `__post_init__(self)`
- `chrom(self)`
- `fragment_matrix(self)`
- `get_slice(self, sl)`
- `get_subregion_slice(self, subregion)`
- `midpoint(self)`
- `plot_region(self)`
  - The Region to use for plotting.  It's overridden, since the FragmentMatrix plots over a pseudo-region (a
- `region_str(self)`
- `start(self)`
- `starts(self)`
- `stop(self)`
- `stops(self)`
- `strand(self)`

#### `TooFewReadsToDownsample`

**Location**: fragment_matrix.py

## Plotting

### tracks.py

#### `smooth1d(arr, window_len, filter_shape="uniform", num_std=3, mode="mirror")`

**Location**: tracks.py

**Description**: 1-D moving-window smoothing with a uniform or gaussian
window. The output has the length of `arr`; it is not trimmed. Near each end
the window extends past the array and `mode` (a `scipy.ndimage.convolve`
boundary mode) fills the missing values. With the default `"mirror"`, the
outer `window_len // 2` positions at each end average real values with
reflected copies of the values just inside the edge. An even `window_len`
covers `[i - window_len // 2 + 1, i + window_len // 2]`, one more position to
the right than to the left. `window_len=None` returns
`arr` unchanged.

#### `VLine`

**Location**: tracks.py

**Description**: Vertical Line plot object (at an x coordinate, in data
coordinates). Fields: `x`, `color`, `alpha`, `linestyle`, `linewidth`.

**Methods**:

- `draw(self, ax)`
  - Draw the line on `ax`, honouring every field. Track `vlines` and
    `Tracks.plot(vlines=...)` both draw through it, once each.

#### `Line`

**Location**: tracks.py

**Description**: Line plot object (y values over a region)

#### `GenomeTrack`

**Location**: tracks.py

**Description**: Base class for a Genome Track

**Methods**:

- `__add__(self, other)`
- `__post_init__(self)`
- `__radd__(self, other)`
- `_materialize_data(self)`
- `_plot(self, ax)`
- `_plot_left(self, ax_main, ax_right)`
- `_plot_right(self, ax_main, ax_right)`
- `chrom(self)`
- `data(self)`
  - The cached result of self._materialize_data()
- `label(self)`
- `plot(self, ax_main, plot_region, ax_right, x_origin, xticks)`
  - Create a plot of all tracks. `x_origin` and `xticks` as in `Tracks.plot`.
- `replace(self)`
- `start(self)`
- `stop(self)`
- `title(self)`

#### `Tracks`

**Location**: tracks.py

**Methods**:

- `get_igv_link(self, local_mount, region, ipython_link)`
  - Load all tracks into IGV.  Prepends 'local_mout' to track.data
- `plot(self, plot_region, width, height_multiplier, vlines, out_fname, title, plot_region_coords, sharey, x_origin, xticks, xlabel, ylabel)`
  - :param plot_region: Override the regions being plotted
  - `title`: figure title, placed 4 points above the top track's title.
  - `x_origin`: data coordinate that x tick labels are measured from, e.g.
    `L // 2` to label distance from the centre of a length-`L` window.
    Defaults to the centre of an `"NA"` pseudo-region and to 0 otherwise.
    Data, `VLine`s and `plot_region` stay in data coordinates.
  - `xticks`: tick positions relative to `x_origin`; ticks outside the
    plotted region are dropped. Without them the ticks
    are 9 evenly spaced positions, or round values around an explicit
    `x_origin`. Tick labels are integers.
  - `xlabel`: x label on the tracks that show coordinates (default: the
    contig name). `ylabel`: y label on every track.

#### `EmptyTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`

#### `OverlaidTracks`

**Location**: tracks.py

**Methods**:

- `__init__(self, tracks_to_overlay, legend)`
- `_plot(self, ax)`

Each overlaid track draws its own `vlines` and `lines`. The overlay's
`vlines` and `lines` start empty and hold only extras added to the overlay.
A sub-track without a `color` draws in the next `OVERLAY_COLORS` entry that no
coloured sub-track uses; the sub-tracks are not modified, so repeated renders
match. A `CoverageTrack` with several coverage types keeps its per-type colours.

#### `VectorTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`

#### `VectorTracks`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`

#### `CutsiteTrack`

**Location**: tracks.py

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `ChipTrack`

**Location**: tracks.py

**Description**: This is different from other tracks in that it draws lines which can be overlaid
WiggleTrack fills on the bottom. Also, can normalize this and smooth.

Input is anything that VplotTrack.materialize_numpy_array can take. It will sum along the FL axis
smooth_by: uses smooth1d to smooth with this window size
normalize: normalizes by total depth in region
scale: for scaling al values by a constant. Useful for comparing tracks of different sequencing depths

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `IntervalTrack`

**Location**: tracks.py

**Description**: Plots intervals in a given color. Can add more tracks using +
Input is a 1d numpy array with values indicating positions marked
A peak from position 105 to 109 should be [105, 106, 107, 108]

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `CpGTrack`

**Location**: tracks.py

**Description**: Plots the positions of GpGs in a region. Input is a fasta filepath

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`
- `title(self)`

#### `VplotDiffTrack`

**Location**: tracks.py

**Description**: Plots a difference of two Vplots.

**Methods**:

- `_plot(self, ax)`
- `_plot_left(self, ax_main, ax_right)`
- `_plot_right(self, ax_main, ax_right)`

#### `VplotDensityDiffTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`
- `_plot_left(self, ax_main, ax_right)`
- `_plot_right(self, ax_main, ax_right)`

#### `VplotTrack`

**Location**: tracks.py

**Description**: :param input: a str or a list of strs of fnames to stack, or a 2d numpy array, or a FragmentArray

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`
- `_plot_left(self, ax_main, ax_right)`
- `_plot_right(self, ax_main, ax_right)`
- `materialize_numpy_array(input, region)`
  - Returns a numpy array of a FM from a variety input types (strings, fragment matrix instances, arrays, ...)
- `title(self)`

#### `MotifTrack`

**Location**: tracks.py

**Description**: input is a pwm numpy array

**Methods**:

- `_plot(self, ax)`
- `from_seqs(seqs)`

#### `CoverageTrack`

**Location**: tracks.py

**Description**: Coverage of a fragment array, or a precomputed 1-D
coverage array. A fragment array input is filtered by `strand` and
`fraction` and turned into `coverage_type` coverage; it is not copied. A
1-D array input is plotted as given; `strand`, `fraction` or
`n_boot_coverage > 0` with an array raises `ValueError`, as does an array
that is not 1-D or whose length differs from the region.

Fields beyond `GenomeTrack`:

- `smooth_window=10`: `smooth1d` window; `None` or 0 for none.
- `n_boot_coverage=0`: number of multinomial resamples drawn behind each
  line. `seed=None` seeds them; equal seeds give identical plots.
- `coverage_type="midpoint"`: one of `"midpoint"`, `"fragment"`,
  `"summed_endpoints"`, `"left_endpoint"`, `"right_endpoint"`, or a tuple
  of them.
- `strand`, `fraction`: fragment filters (`"+"`/`"-"`; a named fraction or
  a `(lo, hi)` length range).
- `legend_suffix=False`: the legend label is `name`. `True` appends
  `" | <type> coverage | (<n> sm win)"`.
- `color`, `scaling_factor`, `linestyle`, `bootstrap_alpha`, `center`,
  `legend`. `color=None` draws the per-type `coverage_type_to_color` colour:
  `midpoint` white, `summed_endpoints` `#ffd43b`, `left_endpoint` `#ff6b6b`,
  `right_endpoint` `#4dabf7`, `fragment` `#51cf66`.

**Methods**:

- `_build_coverage(self, strand, fraction, coverage_type)`
- `_materialize_data(self)`
- `_plot(self, ax)`
- `_smooth(self, cov)`

#### `TfRegionTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`
- `validate_binding_df_scores(self)`

#### `MultiRegonTfRegionTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`
- `get_tf_cov_arrays(self)`

#### `MidpointCoverageTrack`

**Location**: tracks.py

#### `EndpointCoverageTrack`

**Location**: tracks.py

#### `SummedEndpointsCoverageTrack`

**Location**: tracks.py

#### `ReadCoverageTrack`

**Location**: tracks.py

**Description**: Input is a BAM file

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `WiggleTrack`

**Location**: tracks.py

**Description**: Input is a wiggle file

**Methods**:

- `_plot(self, ax)`
- `materialize_numpy_track(input_file, chrom, start, stop, smooth, num_bins)`

#### `SmallFraction`

**Location**: tracks.py

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `NarrowPeakTrack`

**Location**: tracks.py

**Description**: Input is a narrowpeak bed file

**Methods**:

- `_plot(self, ax)`

#### `PeakTrack`

**Location**: tracks.py

**Description**: Input is a bed file or list of regions. This is different from BedTrack in that it plots all intervals on the same line

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `BedTrack`

**Location**: tracks.py

**Description**: :param input: a path to a bed file or a list of Regions

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `EpilogosTrack`

**Location**: tracks.py

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`
  - Main plotting function. Plots chromosome region to matplotlib axis.

#### `ChromHmmTrack`

**Location**: tracks.py

**Description**: Plots a ChromHMM annotation track with colors
Input is a (num_states, num_positions) matrix, where the values are either one-hot encoded or proportions
If one-hot, each position is plotted as a single ChromHMM state. If proportions, states are stacked.
Resolution can be either the same as the region or coarser, in which case the matrix is aligned
'left', 'right', or 'center'

**Methods**:

- `_materialize_data(self)`
- `_plot(self, ax)`

#### `GeneTrack`

**Location**: tracks.py

**Description**: Input is a bed or bed.gz file

**Methods**:

- `_plot(self, ax: axis)`
  - Main plotting function. Plots chromosome region to matplotlib axis.
- `get_free_row(rows, new_gene)`
  - This function returns the first row that can be used to plot the gene.

#### `CoverageDifferenceTrack`

**Location**: tracks.py

**Description**: Minus-strand minus plus-strand coverage of a fragment
array, with a grey zero line. Takes the `CoverageTrack` fields, except that
`n_boot_coverage > 0` raises `ValueError` (a signed difference cannot be
resampled) and a 1-D coverage array input raises `ValueError` when plotted.

**Methods**:

- `_build_coverage(self)`
- `_plot(self, ax)`

#### `StrandSplitCoverageTrack(fa, *, name, colors=STRAND_SPLIT_COLORS, **kwargs)`

**Location**: tracks.py

**Description**: An `OverlaidTracks` of plus-strand coverage (`"fwd
strand"`), minus-strand coverage (`"rev strand"`) and their difference
(`"rev - fwd"`, a `CoverageDifferenceTrack`), titled `name`. `**kwargs`
(e.g. `fraction`, `smooth_window`, `coverage_type`) go to all three;
`n_boot_coverage` and `seed` go to the two strand tracks only. `colors` is `(fwd, rev, difference)`; the default
`STRAND_SPLIT_COLORS` reads on a dark background. On an array oriented
with `make_data_direction_match_strand`, minus is the template strand, so
the difference is template minus coding.

```python
track = StrandSplitCoverageTrack(fa, name="TSS", fraction=(40, 80), smooth_window=200)
L = fa.plot_region.length
fig, axes = Tracks([track]).plot(
    x_origin=L // 2, xticks=[-5000, -1000, 0, 1000, 5000],
    xlabel="Distance from TSS (bp)", ylabel="midpoints",
)
```

## Public Data Resources

### public_data_resources/gencode.py

All loaders return 0-based half-open coordinates.

- `DEFAULT_GENCODE_V49_GFF3`
  - The default GENCODE v49 basic GFF3 on `/efs/analytics`.
- `read_gff3(path)`
  - Read a GFF3 into columns `contig`, `element`, `start`, `stop`, `strand`, `meta`, converting the 1-based closed start to 0-based (`start - 1`; `stop` unchanged).
- `representative_transcript_ids(transcripts)`
  - Map each gene_id to its `MANE_Select` transcript row, else its `Ensembl_canonical` row. Genes with neither are absent. Raises if a gene has two transcripts with the same tag.
- `load_gencode_genes_rdf(ref, path)`
  - One region per gene, spanning its representative transcript. Genes are those with a 5' and a 3' UTR, off chrM/chrY; genes without a MANE or canonical transcript are dropped. `tss`/`tes` are the region boundaries at the 5'/3' end. `ref` must be `"hg38"`.
- `load_tss_rdf(gencode_path)`
  - 16 bp windows with each transcript's 5' base at oriented index 8, grouped by position. `representative` is True on the window of the gene's representative transcript.
- `load_exons_rdf(gencode_path)`
  - Protein-coding exons.

### public_data_resources/expression.py

#### `HematopoieticGeneExpression`

**Methods**:

- `load(cls, counts_path, weights_preset, gencode_path)`
  - Weighted gene expression on gene coordinates from `load_gencode_genes_rdf(path=gencode_path)`, so each gene spans its MANE (else canonical) transcript.
- `load_all(cls, counts_path, weights_preset, gencode_path)`
  - Per-cluster TPMs joined to the same gene coordinates.
