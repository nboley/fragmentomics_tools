# fragmentomics_tools 2.0.0 — simplification plan (read-only)

Base: `version_2-4a-ii` @ **`fa5b450`** (re-read 2026-12-04 ~11:30 UTC; it moved from
`b3ece21` during this work). Author: planning agent. No repository file was edited.
Everything below lives in `/efs/analytics/nathanboley/em_evidence/version_2/simplify/`.

**Premise check.** Your premise is correct, with two corrections.
- [Verified] The 3,431 target is reachable **without any owner-gated API removal**. A full
  prototype of this plan measures **3,359** code lines on `fa5b450` (−293), with
  `loc/loc.py` rules (`replay.py` output, §5).
- [Verified] The baseline is no longer 3,641. F2 (`b3ece21`) added 3 code lines and
  F3/F4 (`7707da5`, `a73cb81`) added 8 more: `fa5b450` measures **3,652 code / 1,655 prose**.
- [Verified] **7 of the 66 mutant-harness entries are already dead at HEAD.** Their anchor text
  matches 0 times in `fa5b450`, so the harness cannot apply them, with or without this plan:
  `ref_phase_review` M1, M2, M3, M11 and `ref_fix` M1, M2, M11 (`probes/anchors_fa5b450_head.txt`).
  The "every harness still kills its mutants" limit can only cover the other 59.

## 1. Result in one table

| | code | prose |
|---|---:|---:|
| `main` | 3,431 | 1,335 |
| HEAD `fa5b450` | 3,652 | 1,655 |
| **This plan (U1–U7, P1, P2), behaviour-preserving** | **3,359** | **1,401** |
| + U5b (owner nod: empty-frame fix) | 3,348 | 1,401 |
| + owner removals, group A (dead or always-raising) | ≈3,124 | ≈1,318 |
| + owner removals, group B (test-only / archive callers) | ≈2,970 | ≈1,298 |

Rows 1–4 are [Verified] measurements of real trees (`main/`, `head_fa5b450/`,
`replay_fa5b450/`, `replay_fa5b450_u5b/`). Rows 5–6 are [Inferred]: AST line spans of the
removed symbols in the prototype, subtracted (`callers/symbol_lines.py`). Per-file numbers
are in `loc_projection.md`.

## 2. How the plan was built and checked

- [Verified] Read all 7 files in full at `3f7e28b` (identical to the `simplify/v2` export, checked by `cmp`),
  plus the `b3ece21` and `fa5b450` library diffs.
- [Verified] **Every unit was prototyped**, not estimated. Each unit is a replace script in
  `proto_edits/` (exact-match, `count == 1` asserted). `replay.py BASE OUT` applies them in
  order to a fresh copy of HEAD and measures after each one. All scripts apply unchanged to
  `b3ece21` and to `fa5b450`, with identical per-unit deltas.
- [Verified] **Differential probe** (`probes/diff_probe.py`): 192 cases run on HEAD and on the
  plan. They cover every touched path: FA/RFA `+`, `sum`, `==`, `str`, mask/subset, truncate, zero_pad,
  5'/3' resize, `merge_fragment_arrays` (7 shapes), `from_fragments_h5` on a real h5 (6 options),
  SRDF attach (serial and fork), geometry follow/refuse on attached arrays, `parallel_apply`
  (9 contracts × `n_workers` 1 and 2), the split methods, sequence getters, every geometry method,
  `overlap_indices` (5 hows × pad × strand × fraction, reciprocal, min_frac_b), `overlaps`, `nearest`,
  `cluster`, `merge`, and Region shifts. **189/192 digests are byte-identical. The 3 that differ are intended**:
  the SRDF MRO gains the private `_FragH5Handles` mixin; the `inplace=` `TypeError` text
  loses its `RegionDataFrame.` prefix; the method `__name__` is the free function's.
  (`probes/diff_head_fa5b450.txt` vs `probes/diff_replay_fa5b450.txt`.)
- [Verified] **The probe caught one wrong edit**, which shows what this check is worth. The first draft deleted the
  `else: assert False, "Unreachable"` in `Region.five_prime_shift`/`three_prime_shift`. That
  branch is **live**: the guard `if not self.strand_is_set:` never calls the method, so a
  strandless region reaches the `else`. The edit was reverted (`proto_edits/u2_region_dead.py` docstring).
- [Verified] **Mutant anchors**: `anchor_check.py` gives identical counts for HEAD and the
  plan (59 × count=1, 7 × count=0 pre-existing). No unit touches an anchor line.
- [Verified] **Callers**: `callers/count_callers.py` (regex over `git` tracked files of the FT
  repo at `b3ece21` and of biomarker-projects HEAD `5c9237c1`; notebooks = code-cell source
  only; `.claude/worktrees` never searched) and `callers/import_scan.py` (AST `ImportFrom`
  scan). The dead agent's `bp_files.txt` was **not** reused: it is a `find` listing that
  includes 20,633 worktree paths and `.notebook_backups`. Its `anchor_check.py`,
  `unused_imports.py` and `libloc.py` were sound and were reused.
- Library suite: see §8. Not run: `tests/`, `--realdata` (the frozen 909-row manifest),
  `make test-equivalence`, and the mutant harnesses. Each needs the implementer's worktree.

## 3. Work units (ordered; each independently committable)

Deltas are code/prose, measured on `fa5b450`. "Fix round" = the F1–F9 round in
`.claude/worktrees/v2-4a-ii`. It has **landed** (`7035269`…`fa5b450`) and the units below apply
cleanly on top of it. The risk column says what a further fix-round edit could invalidate.

### U1 — Unused imports and dead module-top text (−26 / −12)
- **Files/symbols.** `dataframe.py`: drop `copy`, `defaultdict`, `reduce`, `Dict`, `Tuple`, `crc32`,
  `process_map`, `joblib.delayed/Parallel`, `pickle`, `traceback`, the second `import logging`,
  `OutOfBoundsError`, `BigWigReader`, two commented-out import blocks, and the private
  `_bytes_to_float` (0 callers anywhere). `region.py`: drop `os`, `Sequence`, `Union`,
  `get_reference_path`, and the stray `"""from fbio…"""` string after the imports. loc.py counts that string as
  **code**, because it is not a docstring. `fragment_array.py`: drop `functools`, `scipy`,
  `reverse_sum_pool`, and the duplicate `import numpy`.
- **Why behaviour-preserving.** [Verified] `unused_imports.py` finds no in-module use. [Verified]
  `callers/imports.txt` (AST scan of FT and biomarker-projects) finds no caller that imports any dropped name from
  these modules. Two names look unused but **are kept**: `Region` in `dataframe.py` (15 bp notebooks
  import it from there) and `one_hot_encode_sequences` in `region.py` (10 FT modules import it
  from there; it gets a one-line comment).
- **Pins.** Import of every test module; `test_positional_annotation::test_annotation_module_is_layer_2_importable`.
- **Fix-round risk.** None (header lines only).

### U2 — Dead code (−23 / −5)
- `region.py`: the first `Region.shift(self, offset=0)`. A second `shift(self, n)` later in the
  class body replaces it. [Verified] `inspect.signature(Region.shift)` is `(self, n)` at HEAD
  (`probes/probe_edges.log`). Also the `if …: pass  #raise …` block in `__post_init__`. Its condition
  only reads `CONTIG_LENGTHS[self.ref]`, which the line above has already validated.
- `fragment_array.py`: the trailing `pass` in `_get_covered_base_array`; the unused `t` DataFrame
  in `get_start_end_densities` (built, queried, never read); the duplicate `elif k == "max_frag_len"`
  in `RFA.load`; the `else: assert False` in `RFA.five/three_prime_resize` (unreachable: the
  `self.region.five_prime_resize` call above raises first for strandless arrays, probe
  `rfa.5p_resize_nostrand`); the redundant `assert left_amt >= 0` inside `if left_amt > 0` in `zero_pad`;
  and the commented-out `RFA.truncate`.
- **Explicitly NOT in this unit**: `Region.five/three_prime_shift`'s `else: assert False`. It is live (§2).
- **Pins.** Region doctests; `test/fragment_array/*`; probe cases `region.*`, `rfa.5p/3p_*`, `fa.zero_pad_*`.
- **Fix-round risk.** None.

### U3 — Geometry methods ARE the layer-2 functions (−52 / +2)
- **Change.** In `RegionDataFrame`, replace the seven lazy-import wrappers (`region_lengths`,
  `center_on_summit`, `_resize_region_boundaries`, `expand_regions`, `truncate_regions`,
  `resize_regions`, `bin_regions_into_windows`) with class attributes:
  `expand_regions = geometry.expand_regions` and so on, plus `region_lengths = property(geometry.region_lengths)`.
  Add `from fragmentomics_tools import geometry` at module top.
- **Why behaviour-preserving.** [Verified] `geometry` imports only `annotation`, `contig`,
  `numpy`, `pandas` and `tqdm` at runtime, never `dataframe`, so there is no cycle. The `_follows_annotations` wrapper is
  `wrapper(rdf, /, *args, **kwargs)`, which binds as a method. [Verified] The smoke and differential probes show
  identical outputs for positional, keyword and `strand_aware` calls, and for follow/refuse on attached arrays.
  **Visible, not behavioural**: the `TypeError` for a stray keyword reads `expand_regions() got…`
  instead of `RegionDataFrame.expand_regions() got…`. `TestGeometryFamilyHasNoInplace` matches only
  `"inplace"`, so it still passes. `help(rdf.expand_regions)` now shows the real docstring. This
  also retires the drift risk: the method and the free function are now one object.
- **Pins.** `TestGeometryFamilyHasNoInplace` (method and free), `REF_PRESERVING_OPS`,
  `TestEveryEntryPointCarriesArrays`, `TestSrdfFrozenReference[method,free]` (909/909, realdata),
  and mutants R10–R13, M5a and M5c. [Inferred] Those mutants delete a decorator in `geometry.py`, so the method
  and the free path both bypass layer 2, and the method-path killers still fire. **Re-run the 4a_ii
  and 4a_ii_review harnesses for this unit.**
- **Fix-round risk.** Low. No fix commit touches these methods.

### U4 — `dataframe.py` duplication (−56 / −33)
- `split_on_contig` → `return self.split_on_column("contig", contig_groups)`. [Verified] Same
  normalisation, same overlap message, same query string; probe `rdf.split_on_contig*` identical.
- `SampleAndRegionDataFrame` and `SampleDataFrame` each defined `detach_h5` and `close_handles`
  word for word. They move to one private mixin, `_FragH5Handles`, listed first in both bases. [Verified]
  `isinstance`, pickling and pandas `_constructor` are unaffected (probe `srdf/sdf.detach/close`).
- `get_sequence` / `get_one_hot_encoded_sequence`: one positional `_get_seq(...)` call instead of
  a re-spelled keyword list. `_get_seq`: drop the unreachable `else: assert False` that follows
  an `assert seq_type in [...]`.
- `parallel_apply`: one set comprehension classifies records (same three kinds, same error
  messages, `kinds == {"DataFrame"}` replaces the re-scan); the `n_workers == 1` path becomes a
  list comprehension. [Verified] All 9 contract cases are identical for both worker counts.
- `from_beds_merged`: `numpy.all([...])` → `all(...)` with the same message (`all([]) == numpy.all([])`).
- `center_regions_on_tf_motif`: one `TFConv1D(...)` call with `**motifs` instead of two copies
  that differ in two keywords. The inner `with torch.no_grad()` is dropped: it nested inside an outer `no_grad`.
  **Anchors M5b, R5, R5b and R5c are untouched** (the `_apply_geometry(self, recentre, …)` and
  `search = self.drop(...)` lines stay verbatim).
- **Pins.** `test_dataframe::test_split_on_contig`, `test_region_dataframe_ops` split/motif
  (fake scanner), `test_parallel_apply.py`, `test_detach_h5.py`, `test_sdf_findings.py`,
  `test_interval_corner_cases` (`from_beds_merged`), mutants M5b, R5 and R5c.
- **Fix-round risk.** Low. F4 (`a73cb81`) edited `_check_has_fragment_array`, which sits in a separate
  hunk. The script applied cleanly on top of it.

### U5 — `geometry._shift_boundaries`: one `strand_aware` block (−2 / 0)
- Three `if strand_aware:` blocks become one, computed after the unconditional starts/stops.
  There are no data dependencies between them. Probe `rdf.expand_sa`, `rdf.truncate_sa`, `rdf.rrb_sa` identical.
- **Pins.** `test_region_dataframe_ops` strand-aware cases; SRDF manifest rows for `strand_aware`.
- **Fix-round risk.** None (F3/F7 touched `_positional_columns` only).

### U6 — `intervals.py` (−12 / 0)
- `_strand_mask`: drop the `same_strand` parameter. Both callers pass `True`, so the `False` branch is dead.
- `overlap_indices`: `how="left" if how == "anti" else how` replaces a 5-line remap (its
  `outer → outer` arm was a no-op). A private helper `_drop_or_unmatch(idx, fail, how)` replaces the two
  identical "drop for inner/right, null b_pos otherwise" blocks.
- `_coord_cols(df)` replaces three copies of `list(_COLS) + (["strand"] if …)`. `merge`'s
  `same_strand and "strand" in df.columns` becomes `"strand" in df.columns`. These are equivalent because
  `df` gains `strand` only under `same_strand`.
- **Deliberately NOT done**: unifying the two `overlap_bases` branches (pad == 0 uses bioframe's
  overlap columns, pad > 0 recomputes). They are **not equivalent**. [Verified] `pad > 0` with
  `how="right"/"outer"` and an unmatched B row raises `ValueError: cannot convert NA to integer`,
  while `pad=0` returns NA (`probes/probe_edges2.log`). That is a defect (§7), not a refactor.
- **Pins.** [Verified] 77 `ov.*`/`overlaps.*`/`nearest.*`/`cluster*`/`merge.md*` probe cases identical. Also
  `test_interval_corner_cases.py`, `test_interval_real_data.py` (realdata manifest) and
  `make test-equivalence` (bedtools). **Run `test-equivalence` for this unit.**
- **Fix-round risk.** None.

### U7 — `fragment_array.py`: one per-fragment concatenation, one comparison, one `__str__` (−121 / −7)
- New private `_concat_per_fragment(ars)` plus the `_PER_FRAGMENT_FIELDS`/`_METHYL_FIELDS` tuples. They replace
  three hand-written copies of "concatenate starts, stops, weights, 4 methyl arrays; gc only if
  every input has it" in `FragmentArray.__add__`, `RegionFragmentArray.__add__` and
  `merge_fragment_arrays`, plus their 13-keyword constructor calls. `fragment_strands` keeps its
  **two different rules** (`_concat_fragment_strands` lets an empty array pair with None, merge
  refuses), so each caller still computes it itself.
- `_same_fragments(other)` holds the field comparison that both `__eq__` methods repeated. It keeps
  the `sort_in_place()` calls verbatim (see §7: they do nothing), and it keeps the `numpy.bool_` return type
  via `numpy.all([...])`. That return type matters for any doctest that prints `fa == fb` unwrapped.
- `FragmentArray.__str__` takes a `_str_prefix()` hook; `RegionFragmentArray` overrides only the
  prefix, so its 15-line copy of `__str__` goes.
- `_default_fields` is built from one dict (−4). `from_fragments_h5` unpacks `supp_data`
  with conditional expressions and `**methyl` (−14).
- **Why behaviour-preserving.** [Verified] All 47 FA/RFA/merge/from_h5 probe cases are identical. They include
  `str`/`repr`, `_default_fields`, gc partial/both, strand mismatch, max_frag_len mismatch,
  different-region add (downcast to FA, `min` max_frag_len), flip-before-concat, and
  `force_fragment_array`. The `__add__` assertion order is unchanged.
- **Pins.** `test/fragment_array/test_fragment_array.py`, `test_gc_alignment.py`
  (`test_merge_gc_flipped`), `test_fragment_matrix.py`, the fragment_array doctests (the class
  docstring prints `fa + fa2`), the orientation manifest, and ref_fix F1/F4/M4/M5/M8/M14/M17 (anchors untouched).
- **Fix-round risk.** None.

### P1 — Prose, layer-2 modules (0 / −113)
- `intervals.py` −71, `geometry.py` −30, `annotation.py` −12. Removed: measurement narratives
  ("Measured on 964,593 CTCF regions…"), "an earlier version…" paragraphs, the Phase-0 history in
  `_deterministic_order`, the cross-tool survey in `bin_regions_into_windows`, the
  `_check_min_dist` justification, the duplicate pad explanation, and the 23-line `annotation.py` module
  essay. Kept: every contract (row order, positions not labels, bedtools `-s`/`-d`/window
  conventions, `"."` is not a strand match), and the trap that forbids `on=['strand']` in `_cluster_df`.
  The `bin_regions_into_windows` parity rule for old `mode="valid"` moves out of the docstring: it is
  already in `CHANGELOG.md` B13, which must drop its "rule from the docstring" citation in the same commit.
- The geometry comment now says `discover -> snapshot -> compute -> …`, which matches the code (review D2).
- **Pins.** Doctests (`windowed_range`); no executable line changes (code delta 0).
- **Fix-round risk.** Medium for one hunk. F3's `_SCALAR_KINDS` block sits directly under the
  rewritten comment. It applied cleanly on `fa5b450`; a further edit there would conflict textually.

### P2 — Prose, `dataframe.py` / `region.py` / `fragment_array.py` (−1 / −86)
- Removed: `_repr_html_` history (kept: "a display change, not a cleanup"), the "this used to…"
  paragraphs in `reorder_columns`, `equals_rdf`, `_get_seq`, `lift_over` (I20), `intersect`, `from_fragments_h5`
  (auto-flip history), `save` (`np.chararray`); the 9-line `verify_motif_scores` story; the
  `attach_blacklist_regions` measurement (kept: "by position, never by label"); commented-out code
  in `iter_regions` and `from_regions`; owner dates and phase IDs; the stale `:param return_series:`;
  the empty `""" """`; and "# TODO -- add some doc tests". Kept: every `python -O`/raise-not-assert trap (once
  per function), the fork/HDF5 trap, `SampleDataFrame._metadata` must stay a list, the D14
  `midpoint_0` frame explanation, and the `SparseIntVector` misnomer note (CLAUDE.md requires it).
- `iter_regions`: `data = None; yield Region(..., data=data)` becomes `data=None` (the −1 code line).
- **Fix-round risk.** Low-medium. The removed `""" """` is 15 lines below F4's edit; it applied cleanly.

### Totals (on `fa5b450`)
[Verified] 3,652 → **3,359 code (−293)**, 1,655 → **1,401 prose (−254)** (`replay.py head_fa5b450 replay_fa5b450`).
Code headroom under 3,431: **72 lines**. Prose stays **66 above `main`** without removals.

## 4. Owner nod: behaviour-visible, but not an API removal

| Item | Change | Saving | Evidence |
|---|---|---|---|
| **U5b** `resize_regions(discard_invalid_resizes=True)` | Use `_valid_regions_mask` (De Morgan equivalent). An **empty** frame stops raising `TypeError: bad operand type for unary ~` and returns empty | −11 code | [Verified] `probes/probe_edges.log`. Probe `rdf.resize_empty_discard` is the only diff (`diff_u5b.txt`) |
| `RFA.load` debug `print(region)` | Delete the stray stdout line | −1 | [Verified] read, `fragment_array.py` `load()` |
| U3's message text | `TypeError` names `expand_regions()` not `RegionDataFrame.expand_regions()` | — | [Verified] `probes/smoke_methods.py` output |

## 5. Owner decisions — candidate public-API removals (NOT part of the plan)

Caller columns: **FT lib** (other library code, including in-file self-references), **FT tests** (lines in
`test/`+`tests/`; removing these deletes tests and **changes suite totals**), **FT other**
(scripts, background_model), **BP .py**, **BP nb** (code cells only). The format is `lines(files)`.
Counts are regex name matches, not type-resolved. I spot-checked the large BP hits (`get_pfm`,
`filter_outlier_counts`, `three_prime_resize`, …); they are RDF/FA calls, mostly in `archive/` notebooks.
Saving = code/prose lines of the symbol in the prototype (`callers/symbol_lines.py`).

**Group A — no live caller, or the symbol always raises** (≈ −224 code / −83 prose):

| Symbol | Status | FT lib | FT tests | FT other | BP .py | BP nb | Saving |
|---|---|---|---|---|---|---|---|
| `RDF.get_pfm` + `get_pwm` | **Always `TypeError`**: calls `get_one_hot_encoded_sequence` without the required `fasta_path` (on `main` too) | 1(1) | 0 | 0 | 0 | **41(17)** — all already broken | 27/6 |
| `RDF.rdf_from_bed3` | unused | 0 | 0 | 0 | 0 | 0 | 9/0 |
| `RDF.split_on_query` | unused | 0 | 0 | 0 | 0 | 0 | 4/5 |
| `RDF.from_random_regions` | unused | 0 | 0 | 0 | 0 | 0 | 11/7 |
| `RDF.attach_one_hot_encoded_sequence` | unused | 0 | 0 | 0 | 0 | 0 | 4/0 |
| `DataFrameBase`/`RDF.from_fname_s3_or_local` | `DeprecationWarning` since 1.x | 2(2) self | 2(1) | 0 | 0 | 0 | 12/1 |
| `dataframe.NUM_CORES`, `dataframe.DEFAULT_MIN_MAPQ` | unused (BP hits define their own `NUM_CORES`) | 0 | 0 | 0 | 0 | 5(5) local defs | 2/0 |
| `FA.pct_meth_cpgs`, `FA.filter_by_methyl` | **Always `AssertionError`** (`assert False` first line; references nonexistent `num_meth_cpgs`) | 7(1) self | 0 | 0 | 0 | 0 | 32/4 |
| `RFA.from_fname` + `DEFAULT_MIN/MAX_SCALING_FACTOR` | **Always `TypeError`** (CLAUDE.md trap) | 3(1) self | 0 | 0 | 0 | 0 | 29/0 |
| `FA.to_fragment_matrix` | deprecated alias | 0 | 0 | 0 | 0 | 0 | 3/0 |
| `FA.split_into_2_nonoverlapping_fas` | unused | 0 | 0 | 0 | 0 | 0 | 7/5 |
| `get_start_end_densities` | unused | 0 | 0 | 0 | 0 | 0 | 16/5 (+`import sparse`) |
| `unpack_starts_and_stop_vals` | unused (own doctest only → −1 test) | 3(1) self | 0 | 0 | 0 | 0 | 19/9 |
| `Region.intersect_annotation`, `get_annotation_coverage_array`, `get_overlaps_repeat_or_blacklist_mask_array`, `plot_annotations`, `CACHED_READERS` | need `fbio`, absent from the env; these are the suite's **3 skipped doctests** (→ skips 3→0) | self only | 0 | 0 | 0 | 0 | 34/38 |
| `regions_intersect`, `Region.to_bed3_line`, `to_bed6_line`, `bed_strand`, `GLOBAL_FASTA_FILE_CACHE` | unused | 0 | 0 | 0 | 0 | 0 | 15/3 |

**Group B — callers only in tests or archived notebooks** (≈ −154 code / −20 prose):

| Symbol | FT lib | FT tests | FT other | BP .py | BP nb | Saving |
|---|---|---|---|---|---|---|
| `RDF.equals_rdf` | 0 | 2(1) | 0 | 0 | 0 | 7/1 |
| `RDF.to_tsv` | 0 | 1(1) | 0 | 0 | 0 | 13/7 |
| `RDF.split` (generic name: not countable by grep) | n/c | n/c | n/c | n/c | n/c | 14/0 |
| `SRDF.get_sample_count_bounds` + `filter_outlier_counts` (+`trimmed_std`, `tqdm.pandas()`) | 1(1) self | 0 | 0 | 0 | 8(6), `archive/` | 38/0 |
| `intersect_region_dataframes` | 1(1) | 7(2) | 0 | 0 | 0 | 19/5 |
| `SampleDataFrame.dropna` (generic name: n/c) | n/c | n/c | n/c | n/c | n/c | 2/0 |
| `FA.oversampled` + `sampled_to_frac` | 1(1) self | 0 | 0 | 0 | 2(2), `archive/` | 18/5 — **broken for n > n_frags** (§7) |
| `RFA.save` + `RFA.load` | 1(1) | 2(1) | 0 | 0 | 0 | 27/1 |
| `Region.liftover` (alias of `convert_region`) | 0 | 1(1) | 0 | 0 | 0 | 2/1 |
| `Region.get_subregion_from_jitter_and_strand` | 0 | 1(1) | 0 | 0 | 0 | 14/0 |

**Group C — unreleased public names in the new `geometry.py`** (never on `main`, so there are 0 external callers):
`check_nonneg_resize_amounts` (2 in-module uses), `check_truncation_fits`, `check_new_size_alignment`,
`check_new_size_positive` (1 use each). Recommendation: rename with a leading underscore before 2.0.0
ships, so they do not become API by accident. Inlining the three single-use helpers saves ≈6 code /
≈15 prose [Unverified estimate; not prototyped].

**Keep, despite the urge**: `str_concat_columns` (live BP caller
`projects/methylation_assay_dev/strand_asymmetry_work/data.py`); `verify_motif_scores=` (51 call sites
BP lines pass it); `iter_region_row` (mutant M13's anchor); `get_fasta_path` (default for the motif scan).

## 6. Order of execution

U1 → U2 → U3 → U4 → U5 → U6 → U7 → P1 → P2, one commit each. [Verified] The scripts are
order-dependent only within `dataframe.py` (U1 → U3 → U4 → P2). Per commit: `make test` (whole
default target, totals reconciled first), plus `--realdata` for U3/U4/U7 (909/909 frozen
manifest), `make test-equivalence` for U6, and the 4a_ii + 4a_ii_review mutant harnesses for U3/U4.
`anchor_check.py` after each commit. `proto_edits/*.py` can be pointed at a worktree root directly
(`python u3_geometry_delegation.py <worktree>`). Each script asserts its exact preimage, so a moved base
fails loudly instead of misapplying.

## 7. Defects found (pre-existing; reported, not fixed by this plan)

| # | Defect | Evidence |
|---|---|---|
| D1 | `Region.five_prime_shift`/`three_prime_shift`: `if not self.strand_is_set:` never calls the method, so strandless input raises `AssertionError("Unreachable…")` instead of the intended `TypeError` | [Verified] probe `region.5p.None`; the wrong edit that exposed it |
| D2 | `FragmentArray.__eq__` / `RegionFragmentArray.__eq__` are **order-sensitive**: `sort_in_place()` returns a sorted copy that is discarded. The memory note "`RegionFragmentArray.__eq__` sorts+allclose" is half wrong: it compares unsorted | [Verified] `probes/probe_edges.log`: permuted fragments → `False` |
| D3 | `resize_regions(discard_invalid_resizes=True)` on an empty frame raises `TypeError` | [Verified] `probe_edges.log` (U5b fixes it) |
| D4 | `bin_regions_into_windows` on a frame with a **named** index raises `KeyError "None of ['index'] are in the columns"` | [Verified] `probe_edges.log` |
| D5 | `FA.oversampled(n)` for `n > n_frags` raises `ValueError: negative dimensions` (`size=self.n_frags - n`), so `sampled_to_frac(frac > 1)` does too | [Verified] `probe_edges.log` |
| D6 | `RDF.get_pfm`/`get_pwm` always raise `TypeError` (17 BP notebooks call them) | [Verified] `probe_edges.log` |
| D7 | `Region.resize` past a contig end raises `KeyError: 'chr1'` while formatting its own `OutOfBoundsError` message (`CONTIG_LENGTHS[self.chrom]`) | [Verified] `probe_edges2.log` |
| D8 | `overlap_indices(pad > 0, how="right"/"outer")` with an unmatched B row raises `ValueError: cannot convert NA to integer` | [Verified] `probe_edges2.log` |
| D9 | `FA.__add__` assertion message lacks the `f` prefix (prints `{self.max_frag_len}` literally) | [Verified] read |

## 8. Library suite on the prototype

See the appended section at the end of this file (filled in when the background run finished).

## 9. Grade: **B+**

- For: [Verified] the code target is met by measurement, not projection, with 72 lines of headroom and
  no owner-gated removal. [Verified] Every unit is a reproducible, preimage-checked script that applies
  cleanly to the moving base. [Verified] 189/192 differential cases are identical; the 3 diffs are understood.
  [Verified] The differential probe caught and reverted one wrong "dead code" edit. [Verified] 9 latent defects are documented.
- Against: [Unverified] the frozen 909/909 manifest, `tests/`, `test-equivalence` and the mutant
  harnesses were **not run**; the anchor check shows only that each mutant can still be applied. Prose ends **66
  lines above `main`** unless the owner accepts Group A. The owner-decision counts are regex matches,
  not type-resolved. Group C savings are an estimate.
- What would make it A: the implementer's per-unit run of `make test`, `--realdata`,
  `test-equivalence` and the two harnesses, with identical totals and all live mutants killed.
