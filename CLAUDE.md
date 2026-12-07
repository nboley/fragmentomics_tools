# CLAUDE.md — fragmentomics_tools

Conventions and traps for anyone (human or agent) working in this repo.
Everything below was verified against the code; line numbers rot, so re-check
those, but treat the *rules* as binding unless the owner says otherwise.

## Environment & tests

- Test/run env: `/home/nathanboley/miniconda3/envs/biomarker_env/bin/python`
  (torch 2.5.1 CUDA-12.4 build, lightning, zarr 2.18.3, numcodecs 0.13.1).
- **Run the suite via `make test`, never bare `pytest`.** It wraps the run in
  `timeout --signal=KILL 3600`. This suite can *wedge* rather than fail: a
  fork deadlock in `parallel_apply` once ran 12 hours unnoticed, emitting
  nothing at all, because `pytest -q | tail` never reaches EOF if the process
  never exits. Override with `make test TEST_TIMEOUT=7200`, and select a
  different suite with `make test PYTEST_ARGS="tests/ -q"`.
  A kill shows as exit 137 and means it HUNG — that is a finding to diagnose
  (`py-spy dump --pid <pid>`), not a flake to re-run.
- Two suites exist and are easy to confuse: `test/` is the library suite
  and `tests/` is `background_model`. **The default `make test` collects
  both** (`PYTEST_ARGS` is `test/ tests/ fragmentomics_tools/`), plus the
  `fragmentomics_tools/` doctests.
  Baselines, each measured by running it at the stated commit:

  | target | commit, date | result |
  |---|---|---|
  | `make test` | `087d255` (`version_2`), 2026-12-06 | **2 failed / 2185 passed / 0 skipped**, total **2187** (1009 s) |
  | `make test-realdata` | `087d255`, 2026-12-06 | **21 passed** (149 s) |
  | `make test-equivalence` | `087d255`, 2026-12-06 | **67 passed** (677 s) |

  `make test-realdata` was 62 before 2.0.0 and is 21 now. 43 of those tests
  compared the SRDF geometry overrides against the one annotation path; the
  overrides are gone, so the comparison has nothing to compare. What replaced
  them is `TestSrdfFrozenReference`, which checks both the method and the
  free-function path against the frozen manifest.

  `make test` exits nonzero at baseline because of the two missing-data
  failures below; that is expected, not a regression. No test is marked
  `xfail` any more: the widening refusal in `subset_by_region` is now a
  `ValueError` (`3737d50`), so the old strict `xfail(raises=AssertionError)`
  became an ordinary passing test. Older
  figures in this repo's history are not comparable — `make test` only began
  collecting `tests/` in October, so anything below ~1000 predates that.
  **Reconcile the TOTAL first** when two measurements disagree: it is
  invariant under environment, so a matching total means you are looking at an
  environment difference while a differing total means tests went uncollected.
  Both failures are missing data, not defects: `test_slice_encode_big_wig`
  needs an ENCODE bigwig, `test_get_one_hot_encoded_sequence` needs the
  in-package GRCh38 reference. Nothing skips. A few
  `self.log()`-without-Trainer warnings in `tests/` are expected and harmless.
  **`test_formats.py` is PATH-sensitive and this has burned two agents.**
  It drives the `bedToBigBed` and `tabix` *binaries* (plus the other `ucsc-*`
  tools `formats.py` shells out to), not `bedtools`. Without them
  on `PATH` roughly 40 `test_formats.py` tests fail and none of it is a
  regression. The `Makefile` puts `$(PYTHON)`'s own `bin/` first on `PATH` so
  `make test` is self-contained; the failing figure is what you get running
  pytest by hand in a shell without the env activated. Note that
  `2 failed / 557 passed` is an **impossible pair** and means two runs got
  spliced together.
  These numbers move with almost every commit, so **measure them yourself
  before and after your change** rather than quoting this line — the `tests/`
  figure sat at 196 long enough that the gap to reality reached 298 tests,
  which makes a stale baseline useless as the regression check it exists to be.
- **`make test` also runs `--doctest-modules`.** Docstring examples are tests.
  Turning this on found three LIVE defects that the suite and a five-reviewer
  static pass had all missed, so treat a failing doctest as a real signal
  rather than doc drift. Two packages are excluded because they import
  optional deps (`datamanifest`, `fbio`) missing from the test env.
- **`make test` collects no skipped tests.** A skip in its summary is new;
  find what made a test skip before you accept it.
- **Do not pin a `np.random.default_rng` draw in a doctest.** NumPy only
  guarantees stream stability for the legacy `RandomState`; `Generator`
  streams may change between releases, and one doctest already broke that
  way. Assert the invariant (count, membership) instead of the exact draw.
- Run the suite **before and after** any change. A new test that fails against
  production code is a *finding to report*, not something to patch away.

## Use the library — do not hand-roll genomic logic

`dataframe.py` / `intervals.py` / `geometry.py` / `region.py` /
`fragment_array/` already implement the interval, region and fragment
machinery. Reimplementing it by hand is a
recurring failure mode here: it produces two implementations of one rule that
are free to drift apart at boundaries (half-open vs inclusive, padding,
strand), and the divergence fails *silently*.

Sanctioned entry points:

| Need | Use |
|---|---|
| Load a BED | `RegionDataFrame.from_bed(path, ref=...)` — `ref` is **required** |
| Merge several BEDs | `RegionDataFrame.from_beds_merged(...)` |
| Blacklist / exclusion filtering | `a[~a.intervals.overlaps(b)]` or `a.iloc[intervals.overlap_indices(a, b, how="anti").a_pos]` (same rows and order, also with duplicate index labels) |
| Rows overlapping every other set | `a.intervals.overlapping(b, c)` — whole rows of `a`, not clipped |
| Boolean overlap mask | `a.intervals.overlaps(b)` / `intervals.overlaps(a, b)` |
| Overlap index pairs | `a.intervals.overlap_indices(b)` / `intervals.overlap_indices(a, b)` — returns row *positions* (`a_pos`, `b_pos`), not index labels |
| Merge overlapping intervals | `rdf.intervals.merge()` / `intervals.merge(rdf)` |
| Nearest neighbours | `a.intervals.nearest(b)` / `intervals.nearest(a, b)` |
| Connected components | `a.intervals.cluster()` / `intervals.cluster(a)`, or with `b` |
| Resize / pad regions | `.expand_regions(...)`, `.resize_regions(...)`, `.truncate_regions(...)`, or the same-named `geometry` free functions — both take one path that follows (or refuses) any attached positional annotation, e.g. fragment arrays |
| Tile regions into windows | `.bin_regions_into_windows(window_size, stride=...)` — no `mode`; regions must already fit |
| Attach fragments to regions | `SampleAndRegionDataFrame.attach_fragment_arrays(...)` |
| Per-region fragment loading | `RegionFragmentArray.from_fragments_h5(...)` |
| Transform every attached array | `srdf.map_fragment_arrays(fn, n_workers=...)` — same worker pattern as `fragment_array_callback`, input frame unchanged |
| One-base 5' / 3' end per row | `rdf.five_prime_ends()` / `three_prime_ends()` — strand-aware (`.` counts as +); chain `resize_regions(N)` to put the end at oriented index `N // 2` |
| Build a sample sheet | `SampleDataFrame.from_tsv(path, sample_ids=None)` — accepts `frag_h5` or `h5_path` |
| Gene coordinates | `load_gencode_genes_rdf(ref, path)` — each gene spans its **MANE Select** transcript, else its `Ensembl_canonical` one; genes with neither are dropped |
| Sequence per region | `rdf.get_sequence(fasta_path, ...)`; `one_hot=True` returns a 4 x length int8 array per region |

The interval algebra lives in `fragmentomics_tools.intervals`, backed by
`bioframe`; resizing and binning live in `fragmentomics_tools.geometry`, and
the `RegionDataFrame` methods delegate to it. The library does not import
`pybedtools` — it is kept only in `environment.yml` and `requirements.in` for
`scripts/band_model/build_inactive_regions.py`, which uses it directly and handles the
`bedtools`-on-`PATH` hazard itself.

## Superseded code — do not build on it

`fragmentomics_tools/bias_correction/` is **v1 and superseded**. See
`BIAS_CORRECTION_REVIEW.md` for the full findings. Known-broken or misleading:
targets merged across samples (destroys the between-sample variance the model
needs), hardcoded `total_count=1000`, magic NB constants, `.cuda()` calls
inside `Dataset.__getitem__`, and hardcoded `/scratch/...` and `/home/nboley/...`
paths that no longer exist.

The live replacement is `background_model_core.py` plus the `background_model/`
package, developed on branch `background-model-v2` with designs in `docs/`.
Layout: shared definitions stay top-level
(`constants`, `hexamers`, `tracks`, and `fragment_lengths`, which holds
`FragmentLengthDist`/`fl_end_weight` so model code never has to import
`simulator/`); the 12-track band model is
`background_model/band_model/` (config, store, preprocess, sample_sheet,
dataset, train, inference, correction, measure_throughput); the cut-site
simulator is `background_model/simulator/`. `scripts/` mirrors this with
`simulator/`, `band_model/`, `ctcf/`, `cut_site/` and `analysis/`
subdirectories; a script's repo-root `sys.path` pin depends on its depth.

## Frozen statistical core

`background_model_core.py` is the statistical specification — its module
docstring is authoritative. **Changes to statistical semantics require explicit
owner approval**: the likelihoods, masking rules, per-count loss normalization,
the `log_dispersion_init` offset, and the mask/`lgamma` guard ordering. Consume
its primitives (`jitter_matrix`, `reverse_complement_track_permutation`,
`predict_profile`, the losses) rather than reimplementing them.

Engineering work — plumbing, config, containers, tests, I/O layout — is fine
without a sign-off. Anything that changes computed results is not.

## Writing PyTorch / Lightning code

`docs/pending/pytorch_canonical_research.md` is a 21-rule reference compiled
from official docs, community style guides and published agent rulesets, each
rule carrying a source URL and a bad/good contrast. It is scoped to a *research*
codebase — rules justified only by production-serving concerns are marked as
such, so don't import them here. It is also explicit about its own gaps
(couldn't verify the Lightning style-guide page; most `torch.compile` guidance
targets 2.6+ while we pin 2.5.1; sources conflict on the `weights_only`
default), so treat it as a strong prior, not scripture.

Worth reading before writing model or training code, and worth checking a review
against. Its Tier-1 "silent correctness" rules are the ones that matter: applied
to this repo they found a real latent bug — `predict_profile` left the module in
`eval()` with nothing restoring it, which `BatchNorm1d` makes mode-sensitive
*regardless of dropout rate*, so the `--dropout 0.0` convention would not have
saved us. Fixed in `e8b7ca5`. The other Tier-1 rules passed, which is the more
useful half of the result: `.cpu().numpy()` only inside inference entry points,
and `4 ** torch.arange(...)` inside `register_buffer` rather than rebuilt per
forward.

## Known traps (each cost real debugging time)

- **`Region(strand=".")` normalizes `.strand` to `None`.** Asserting
  `strand == "."` therefore fails on the ordinary strandless path. Accept
  `{None, ".", "+"}`.
- **Minus-strand regions are NOT flipped on construction.** `from_fragments_h5`
  always returns data in genomic order with `is_flipped=False`, regardless of
  the region's strand. Orientation is deferred to the consumer layer via
  `reverse_strand()` or `make_data_direction_match_strand()`. The correction
  applier requires unflipped input — query strandless or plus-strand, then
  orient at the aggregation layer.
- **`subset_by_region` REFUSES a flipped array, deliberately.** It raises
  `ValueError` when `is_flipped=True`, and `on_resize` inherits that. The reason
  is a frame mismatch: the trims are computed in **genomic** coordinates off
  `self.region`, while `truncate` applies them in the array's **local
  data-order** frame. Those coincide only while unflipped — `reverse_strand`
  sets `starts_0 = length - stops_0` and flips the flag but leaves `self.region`
  genomic, so on a flipped array local index 0 is the genomic *right* edge and
  the trims land on the wrong ends. Before the guard this was silent: region
  `1100-3011` returned **6 fragments from the wrong side** where 5 is correct,
  with a differing `dense_array`. Every geometry op reaches this guard,
  because each one's `on_resize` hook delegates to `subset_by_region`.
  **Subset first, orient afterwards** — never the reverse. It refuses rather
  than converts, because `truncate` is correct in its
  own frame and is shared by `left_resize`/`right_resize`/`jitter`. It is a
  `raise`, not an `assert`, so `python -O` cannot strip it; do not "tidy" it
  into an assert.
- **`subset_by_region` relabels strand but does NOT reverse data.** A
  strandless array subset onto a stranded subregion takes the subregion's
  strand, but its data stays in genomic order with `is_flipped=False`. Orient
  it afterwards with `reverse_strand()` or `make_data_direction_match_strand()`.
- **`drop_duplicate_fragments()` keys on (start, stop) by default.**
  `include_strand=False` is the default, so same-coordinate fragments on
  opposite strands collapse to one. Strand-asymmetry work must pass
  `include_strand=True`.
- **`bed_df` / `save_as_bed` write BED6**: `contig, start, stop, name, score,
  strand`, no header. Missing `name`/`score` become `.`/`0`. A fractional
  `score` is written unchanged, and UCSC tools reject it; only a float column
  whose values are all integral is written as integers.
- **`test/fixtures/srdf_differential_manifest.tsv` is a frozen reference, not a
  fixture to regenerate.** 911 rows digesting **every**
  `RegionFragmentArray.__init__` field (list derived from the signature) for 8
  SRDF geometry transforms × 4 datasets (`plain`, `weighted`, `reindexed`,
  `oriented`), including 8 refusal rows. It is the only reference for SRDF
  geometry behaviour, and `TestSrdfFrozenReference` checks both the method
  and the free-function paths against it. `status` is part
  of the comparison keys and `TestSrdfManifestIntegrity` guards coverage and the
  field list, so adding a constructor field fails until someone re-captures
  deliberately. **Never regenerate it to clear a diff** — a `bioframe` change
  once moved `merge` output by 592 real intervals and was written up in a design
  doc as a deliberate fixture movement.
- **`_switch_plus_with_minus_and_minus_with_plus` compares `str` against
  `|S1` bytes.** The `from_fragments_h5` call site that used it was removed
  (autoflip removal), but the function survives for `reverse_strand()` and
  `strand_bias.py`. Those callers receive `dtype="U1"` arrays (normalised by
  `__init__`), so the string comparison works. If you add a new caller that
  passes raw h5 byte data, the comparison will silently match nothing.
- **`SparseIntVector` is a misnomer** — only `coords` are ints; `data` keeps
  its dtype and densifies as `values.dtype`, so fractional correction weights
  survive. Do not "tidy" it to match its name; that would floor every weight
  < 1 to zero and make corrected pileups quietly wrong. See its docstring.
- **`reverse_complement_track_permutation` is NOT dead code** — `scripts/ctcf/ctcf_pileup_run.py`
  uses it to orient minus-strand CTCF sites, so do not delete it when refactoring
  the track models.
- **fl bands are half-open** `[lo, hi)`: `(40, 65)` captures 40–64.
- **Never identify tqdm's monitor thread by name.** `TMonitor` is named
  `tqdm_monitor` only from tqdm **4.69.0**; the pinned env has 4.67.1, where it
  is an anonymous `Thread-N`. Two `parallel_apply` guard tests asserted the
  name and so failed here while passing wherever they were written. Use the
  `monitor` attribute tqdm stores on the class that built the bar. Related:
  tqdm creates a new monitor only when the inherited one is absent or dead, so
  a subclass shares the base's unless you clear it first.
- **Store/zarr pinning**: the zarr store is v2 format; `zarr==2.18.3` with
  `numcodecs==0.13.1`. Newer numcodecs privatized symbols zarr 2.18 imports,
  which breaks at import time — pin both together.

## Working agreements

- Never commit `COORDINATION.*.md` / `STATUS.*.md` (gitignored per-worktree
  process state) or stray `*.csi` index files.
- Large artifacts (stores, checkpoints, pileup arrays) live on EFS or S3 and
  are never committed.
- **Analysis figures ARE committed**, narrowing the rule above.
  `docs/pending/*.md` embed their figures by relative path, and an uncommitted
  figure means every one of those image references is broken for anyone who
  has only the repo — the analysis doc alone carries 11. Scale is modest:
  `docs/pending/training_analysis_plots/` is ~2.7 MB for 18 PNGs.
  Still never committed: training runs' own output (`lightning_logs/`,
  `checkpoints/`, per-epoch metrics), which belongs on EFS under the run
  directory. The distinction is *curated figure that a document references*
  versus *raw artifact a run emitted*.
