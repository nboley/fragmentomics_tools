# fragmentomics_tools API Documentation

## Table of Contents

- [Region & Fragment](#region-&-fragment)
- [Core DataFrames](#core-dataframes)
- [Fragment Arrays](#fragment-arrays)
- [Plotting](#plotting)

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
- `bed_strand(self)`
  - Return strand if strand in '+-.' and '.' if None
- `cmp(self, region, chrom_ordering)`
  - If regions intersect, return 0
- `convert_region(self, unique_liftoverer: RegionLiftOver)`
  - Returns a copy of converted into the new reference.
- `five_prime_resize(self, new_length)`
- `five_prime_shift(self, offset: int)`
  - Shift the five prime end of region 'offset' basepairs towards the three prime end.
- `flip_strand(self)`
- `from_region_str(cls, region_str, ref: str, data)`
- `get_annotation_coverage_array(self, annotation_names)`
  - :param annotation_names: ex: ['repeat_masker'] one of fbio.annotation.ANNOTATION.keys()
- `get_bed_coverage_array(self, bed_path)`
  - :param bed_path:
- `get_coverage_array(self, regions)`
  - Gets a coverage array of the number of pileup intersections with the regions in regions.
- `get_one_hot_encoded_sequence(self, reference_fasta, reverse_complement_sequence_if_minus_strand: bool)`
  - get the sequence of a region from a fasta file
- `get_overlaps_repeat_or_blacklist_mask_array(self)`
  - :return: A boolean array which is True everywhere the region intersects a repeat element or an element
- `get_resize_start(start: int, current_size: int, new_size: int, strand)`
- `get_resize_starts(start, current_size, new_size, strand)`
- `get_sequence(self, reference_fasta)`
  - get the sequence of a region from a fasta file
- `get_subregion_from_jitter_and_strand(self, output_size: int, jitter: int, strand)`
- `intersect(self, other: Region)`
  - >>> x = Region('chr1', 10, 20)
- `intersect_annotation(self, annotation_name: str)`
  - Intersects this Region with a annotation_name
- `intersect_with_bed(self, bed_path)`
- `intersects(self, other: Region)`
  - >>> x = Region('chr1', 10, 20)
- `is_minus_strand(self)`
  - Return True if the strand is set and it is -
- `is_subregion(self, other: Region)`
  - Returns True if other is contained within self.
- `left_resize(self, new_length)`
- `left_shift(self, offset: int)`
- `length(self)`
- `liftover(self)`
  - Alias for convert_region.
- `midpoint(self)`
- `name(self)`
- `parse_region_str(s)`
  - Parses a string into chrom, start, stop, strand
- `plot_annotations(self, annotation_names)`
  - Plots annotation tracks over this region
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
- `to_bed3_line(self)`
  - contig start stop
- `to_bed6_line(self, name, score)`
  - contig start stop
- `truncate(left_amt, right_amt)`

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

#### `DataFrameBase`

**Location**: dataframe.py

**Methods**:

- `__init__(self, data)`
- `_constructor(self)`
- `_parallel_apply(self, fn, n_workers, verbose)`
- `_repr_html_(self)`
- `df(self)`
  - Cast to a normal pandas dataframe
- `from_fname_s3_or_local(cls, fname)`
- `parallel_apply(self, fn, n_workers, verbose)`
- `reorder_columns(self)`
- `to_string(self)`
  - When formatting for pandas dfs columns are sometimes dropped and then the

#### `RegionDataFrame`

**Location**: dataframe.py

**Methods**:

- `__and__(self, other)`
- `__init__(self, data)`
- `_error_on_invalid_new_starts(new_start)`
- `_error_on_invalid_new_stops(rdf, new_stop)`
- `_get_fragment_coverage_sum(self, in_fname: str, sorted)`
  - For each region, get the fragment coverage for in_fname, which is a fragment coverage bigwig or fragment bed
- `_get_fragment_coverage_track(self, in_fname: str)`
  - :param in_fname: a bigwig or fragments h5 file
- `_get_seq(self, fasta_path, seq_type, reverse_complement_sequence_if_minus_strand, verbose)`
- `_required_columns(self)`
- `_resize_region_boundaries(self, left: int, right: int, inplace: bool, strand_aware: bool, discard_invalid_resizes: bool)`
- `_valid_regions_mask(self, new_start, new_stop, discard_buffer_bp)`
  - Add TF related columns and set start/stop to be the start/stop of the tf. Each region in the output will be `target_len` long. The max tf score involves
- `attach_blacklist_regions(self, bed_fname)`
- `attach_one_hot_encoded_sequence(self)`
- `attach_sequence(self)`
- `bases_overlap_with_bed(self, bed_file)`
  - Finds intersection between RegionDataFrame and some bed file, returning the number of overlapping bases
- `bases_overlap_with_beds(self, bed_files, num_cores)`
  - Finds intersection between RDF and a list of bed files, returning list of number of overlapping bases
- `bed_df(self)`
- `bin_regions_into_windows(self, window_size, stride)`
  - Multiply all regions by tiling windows across each region in self.
- `center_on_summit(self)`
  - Center regions on summit, resize the regions, and then drop the summit column.
- `center_regions_on_tf_motif(self, target_tfs, target_len: int, tf_search_width, num_workers: int, batch_size: int, cuda: bool, verify_motif_scores: bool, inplace: bool, unique_regions: bool, shuffle_tf_motif: bool, default_jaspar: bool, shuffle_tf_seed: int, quiet: bool)`
  - Add TF related columns and set start/stop to be the start/stop of the tf. Each region in the output will be
- `concat(rdfs)`
- `downsample_stratified_by_label(self, max_features_per_label)`
  - Downsample so that there is at most `max_number_of_samples_per_label` for each label.  Useful for quick
- `drop_overlapping_regions(self, other_rdf)`
  - Masks blacklist regions, returning a new dataframe with regions that don't overlap blacklist regions.
- `equals_rdf(self, other)`
  - Checks if two region dataframes have identical regions, in the same order.
    Was `__eq__`, which broke pandas element-wise `==`.
- `expand_regions(left_amt: int, right_amt: int, inplace: bool, strand_aware: bool, discard_invalid_resizes: bool)`
- `from_bed(cls, in_bed_file, ref)`
  - Convenience function to load from a bed file.
- `from_beds_merged(cls, in_bed_files, ref, chroms, bed_filter_callback)`
  - Reads in multiple beds, concatenates and merges them, safely truncating to get rid of strand
- `from_fname_s3_or_local(cls, fname)`
- `from_random_regions(cls, size, region_lengths, ref, chroms)`
  - Create a RegionDataFrame from a random set of regions
- `from_regions(cls, regions, ref: str)`
  - Create a RegionDataFrame from a set of regions
- `get_fasta_path(self)`
- `get_fragment_coverage_sum(self, in_fnames, num_cores, sorted, verbose)`
  - For each region, return the sum of the number of reads in in_fnames
- `get_fragment_coverage_track(self, in_fnames, num_cores, verbose)`
  - :param in_fnames: file or list of bigwig or fragment h5 files
- `get_interval_dict(self, data_cols, expand_upstream: int, expand_downstream: int)`
  - :param data_cols: if None, use dataframe's row index as the return
- `get_one_hot_encoded_sequence(self, fasta_path, reverse_complement_sequence_if_minus_strand, verbose)`
- `get_overlapping_base_counts(self, bed_file, rsuff, sorted)`
  - Returning the number of overlapping bases in an intersection between a RDF and bed file
- `get_pfm(self, reverse_complement_sequence_if_minus_strand, verbose)`
  - Get the pfm by stacking up the sequence over all regions.
- `get_pwm(self)`
- `get_sequence(self, fasta_path, reverse_complement_sequence_if_minus_strand, verbose)`
- `intersect_with_bed(self, bed_file_path, sorted, rsuff)`
  - Finds intersection between RegionDataFrame and some bed file
- `intersect_with_rdf(self, *args, **kwargs)`
  - REMOVED. Raises `AttributeError` pointing at `join_on_overlap`. The old
    name claimed to return intersections but never did -- see `join_on_overlap`.
- `iter_region_row(self)`
  - iterates over dataframe rows with the region, each item yielded will be: (region, row)
- `iter_regions(self)`
- `join_on_overlap(self, other, sorted, rsuff, **intersect_kwargs)`
  - Joins rows whose regions overlap. Returns the WHOLE self interval for each
    overlapping pair (bedtools `-wa -wb`), NOT the geometric intersection.
- `label_balanced(self, column_name, random_state)`
  - Return a copy of self with balanced labels.
- `lift_over(self, new_ref, transfer_columns, remove_non_liftoverable_regions)`
  - Lifts over RegionDataFrame to a new reference
- `merge_regions(self)`
- `nrow(self)`
- `overlaps_rdf(self, query: RegionDataFrame, max_distance: int)`
  - Returns a boolean series of which regions overlap the other dataframe
- `overlaps_with_bed(self, bed_file, invert, min_size)`
  - Finds intersection between RegionDataFrame and some bed file, returning a True/False array
- `overlaps_with_beds(self, bed_files, num_cores)`
  - Finds intersection between RegionDataFrame and a list of bed files, returning a list of True/False arrays
- `rdf_from_bed3(cls, fname, ref, nrows, label)`
- `ref_path(self)`
- `region_lengths(self)`
- `region_mask(self, region)`
  - Returns a mask of this dataframe of all regions which intersect region
- `resize_regions(self, new_size, inplace: bool, discard_invalid_resizes: bool, discard_buffer_bp: int)`
- `save_as_bed(self, path)`
- `set_binary_label(self, on_query, off_query, drop_unlabeled_records, inplace, label_column)`
  - Add a label column.
- `set_binary_label_by_thresholds(self, columns, on_threshold, off_threshold, drop_unlabeled_records, inplace, label_column)`
  - Applies on/off thresholds to columns and sets the label column.
- `sort(self, inplace)`
  - Sorts dataframe by contig, start, and stop (same as pybedtools)
- `split(self, num_sections)`
- `split_on_column(self, column_name, value_groups)`
- `split_on_contig(self, contig_groups)`
- `split_on_query(self, query)`
  - Split self into two dataframes.
- `to_tsv(self, path_or_buf, columns)`
  - Using this function to write regions dataframes to disk facilitates writing and also
- `truncate_regions(left_amt: int, right_amt: int, inplace: bool, strand_aware: bool, discard_invalid_resizes: bool)`
- `unique_regions(self, by, best_by, ascending_best: bool)`
  - Remove

#### `SampleAndRegionDataFrame`

**Location**: dataframe.py

**Methods**:

- `_check_has_fragment_array(self)`
- `_resize_region_boundaries(self, left: int, right: int, inplace: bool, strand_aware: bool, discard_invalid_resizes: bool)`
- `attach_fragment_arrays(self)`
- `bin_regions_into_windows(self, window_size, stride)`
- `expand_regions(self)`
- `filter_outlier_counts(self, min_frags, num_sd, return_stat_columns)`
- `get_sample_count_bounds(self, num_sd)`
- `has_fragment_array(self)`
- `init_from_rdf_and_sdf(cls, rdf, sdf)`
- `load_fragment_arrays(self, n_workers, verbose, max_frag_len: int, generate_weights_callback, fragment_array_callback)`
- `reorder_columns(self)`
- `reset_fragment_array_weights(self)`
  - Set the fragment array weights to zero.
- `resize_regions(self, new_size)`
- `set_fragment_array_gc_weights(self, normalizer)`
- `set_fragment_array_weights(self, model, n_workers)`

#### `FlDist`

**Location**: dataframe.py

**Methods**:

- `__init__(self, fl_df)`
- `init_from_sdf(cls, sdf)`
- `plot(self, figsize, legend, max_frag_len, include_reference)`
- `subset_by_sample_ids(self, sample_ids)`

#### `SampleDataFrame`

**Location**: dataframe.py

**Methods**:

- `__init__(self, data)`
- `dropna(self)`
- `fl_dist(self)`
- `label_balanced(self, column_name, random_state)`
  - Return a copy of self with balanced labels.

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
FragmentArray(n_frags=6, length=5, starts_0=[-1, 2, 3, 3, 4, 4], stops_0=[3, 4, 5, 6, 7, 8], weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], first_covered_base_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], last_covered_base_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], num_cpgs=[0, 0, 0, 0, 0, 0], num_meth_cpgs=[0, 0, 0, 0, 0, 0], max_frag_len=10)

You can add two FragmentArrays over different regions as long as the region lengths are the same.  It
produces a fragment array with a "Pseudo-Region" (a region with "NA" for its chromosome, and a start of 0)
>>> fa2 = FragmentArray(starts_0=[-1,2,3], stops_0=[3,4,5], length=5, max_frag_len=10)
>>> fa + fa2
FragmentArray(n_frags=6, length=5, starts_0=[-1, 2, 3, -1, 2, 3], stops_0=[3, 4, 5, 3, 4, 5], weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], first_covered_base_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], last_covered_base_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], num_cpgs=[0, 0, 0, 0, 0, 0], num_meth_cpgs=[0, 0, 0, 0, 0, 0], max_frag_len=10)

**Methods**:

- `__add__(self, other)`
  - Adds two FragmentArrays together.  Both FragmentArrays must have the same region length.
- `__eq__(self, other: FragmentArray)`
  - >>> fa1 = FragmentArray([-1,2,3], [3,4,500], 100, 511)
- `__init__(self, starts_0, stops_0, length: int, max_frag_len: int, validate_data: bool, fragment_strands, weights, first_covered_base_weights, last_covered_base_weights, num_cpgs, num_converted_cpgs, num_cytosines, num_converted_cytosines, is_flipped: bool)`
  - A FragmentArray is a collection of fragments stored in a spare-array-like coordinate format.  The
- `__radd__(self, other)`
- `__repr__(self)`
- `__str__(self)`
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
- `build_coverage_counts(self, fl_bands, split_strand, return_sparse)`
- `dense_array(self)`
  - Returns a dense array who's axes are fragment_length/midpoint over the region
- `downsampled(self, n, random_state)`
  - :param n: number of fragments to keep
- `downsampled_frag_lens(self, frag_len_acceptance_prbs)`
  - Downsample self where the acceptance probability for a fragment is taken from frag_len_acceptance_prbs.
- `drop_duplicate_fragments(self)`
- `filter_by_methyl(self, num_cpgs, num_meth_cpgs, pct_meth_cpgs)`
  - Filters by the min and max number of CpGs, max and min number that are methylated, and / or pct methylated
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
- `oversampled(self, n)`
  - Takes fragments, returns all of them, plus some oversampled
- `pct_meth_cpgs(self)`
- `plot(self)`
- `plot_region(self)`
  - The Region instance to use for plotting
- `reset_cutsite_bias_weights(self)`
- `resize(self, new_size: int)`
- `resize_offset(self, new_size: int, region)`
  - Return the integer offset for fragment starts/ends when asking for
- `reverse_strand(self)`
  - Create a copy of self with the strand and fragment matrix reversed
- `right_resize(self, new_length)`
  - Resize self to new_length by modifying self.stop
- `sample_with_replacement(self, n)`
- `sampled_to_frac(self, frac, random_state)`
- `shape(self)`
- `shift_and_zero_pad(self, shift_amt)`
  - Shift all fragments by shift_amt and then remove all fragments that don't overlap self.
- `sort_in_place(self)`
- `split_into_2_nonoverlapping_fas(self, sample_size, seed)`
  - Split into 2 fragment arrays with 'sample_size' distinct fragments in the first, and the
- `split_into_k_nonoverlapping_fas(self, sample_size, k)`
  - Split into 'k' fragment arrays with 'sample_size' distinct fragments in each.
- `split_into_nonoverlapping_fas(self, sample_sizes, seed)`
  - Split into fragment arrays with 'sample_size' distinct fragments in each.
- `subset(self, indices, validate_data)`
  - Return a subset of self for the fragmnets in indices.
- `subset_by_fragment_strand(self, strand)`
  - Return two fragment arrays each containing the fragments on either strand.
- `subset_fragment_lengths(self, min_frag_len, max_frag_len)`
- `to_fragment_matrix(self)`
- `truncate(left_amt, right_amt)`
  - Make self smaller by left_amt and/or right_amt
- `valid_idxs(starts_0, stops_0, length: int)`
  - Returns a boolean array to filter out fragments that do not overlap a desired length
- `vplot(self, sum_pool_by, title)`
- `zero_pad(self, left_amt, right_amt)`

#### `RegionFragmentArray`

**Location**: fragment_array.py

**Methods**:

- `__add__(self, other)`
  - Adds two FragmentArrays together.  Both FragmentArrays must have the same region length.
- `__eq__(self, other: RegionFragmentArray)`
  - >>> fa1 = RegionFragmentArray([-1,2,3], [3,4,500], Region('chr1', 0, 100), 511)
- `__init__(self, starts_0, stops_0, region: Region, max_frag_len: int, validate_data: bool, fragment_strands, weights, first_covered_base_weights, last_covered_base_weights, num_cpgs, num_converted_cpgs, num_cytosines, num_converted_cytosines, is_flipped: bool)`
- `__str__(self)`
- `_shift_boundaries(left, right, validate_data)`
  - Modify the length of self.region without changin fragments.
- `chrom(self)`
- `five_prime_resize(self, new_length)`
  - Resize self by modifying the five prime end.
- `fragment_matrix(self)`
- `from_fname(cls, fname: str, region: Region, min_mapq: int, max_frag_len: int, include_fragment_strand, flip_data_to_match_region_strand, background_model, min_background_scaling_factor: float, max_background_scaling_factor: float)`
- `from_frag_bed(cls, in_frag_bed: str, region: Region, min_mapq: int, max_frag_len: int)`
  - Read an indexed frag bed.
- `from_frag_length_midpoint_dense_array(cls, dense_array, region)`
- `from_fragments_h5(cls, in_fragments_h5, region: Region, max_frag_len: int, generate_weights_callback)`
  - :param flip_data_to_match_region_strand: If True, the data is placed on the strand matching the region strand (if set).
- `init_from_fragment_array(cls, fa: FragmentArray, region: Region)`
  - Convenience function to add a region toa  base fragmnet array
- `is_minus_strand(self)`
- `load(cls, fname)`
- `make_data_direction_match_strand(self)`
- `mask_overlapping_fragments(self, mask_regions, expansion)`
- `midpoint(self)`
- `midpoint_0(self)`
- `midpoints(self)`
- `plot_region(self)`
  - The Region instance to use for plotting
- `resize(self, new_size: int)`
- `resize_offset(self, new_size: int)`
  - Return the offset for fragment starts/ends when asking for a resize of this region
- `reverse_strand(self)`
  - Create a copy of self with the strand and fragment matrix reversed
- `save(self, fname)`
- `shift_and_zero_pad(self, shift_amt)`
- `start(self)`
- `starts(self)`
- `stop(self)`
- `stops(self)`
- `strand(self)`
- `subset_by_region(self, subregion)`
- `three_prime_resize(self, new_length)`
  - Resize self by modifying the three prime end.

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

#### `VLine`

**Location**: tracks.py

**Description**: Vertical Line plot object (at an x coordinate)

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
- `_plot_extras(self, ax)`
- `_plot_left(self, ax_main, ax_right)`
- `_plot_right(self, ax_main, ax_right)`
- `chrom(self)`
- `data(self)`
  - The cached result of self._materialize_data()
- `label(self)`
- `plot(self, ax_main, plot_region, ax_right)`
  - Create a plot of all tracks
- `replace(self)`
- `start(self)`
- `stop(self)`
- `title(self)`

#### `Tracks`

**Location**: tracks.py

**Methods**:

- `get_igv_link(self, local_mount, region, ipython_link)`
  - Load all tracks into IGV.  Prepends 'local_mout' to track.data
- `plot(self, plot_region, width, height_multiplier, vlines, out_fname, title, plot_region_coords, sharey)`
  - :param plot_region: Override the regions being plotted

#### `EmptyTrack`

**Location**: tracks.py

**Methods**:

- `_plot(self, ax)`

#### `OverlaidTracks`

**Location**: tracks.py

**Methods**:

- `__init__(self, tracks_to_overlay, legend)`
- `_plot(self, ax)`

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

**Methods**:

- `_build_coverage(self)`
- `_plot(self, ax)`

