# Layering `RegionDataFrame`

Design for restructuring `dataframe.py` in the fork. Clean break — no
compatibility shim, no deprecation period.

## Problem

`RegionDataFrame` had 61 methods spanning concerns that share nothing but the
rows they sit on. The interval-API work has since removed the algebra and
fragment-coverage buckets, taking it to **44**; the table below is the state
this design was written against, and the two consequences under it still hold
for every bucket the work has not reached.

Recount with `python -c` over `ast.parse`, not against this table.

| Concern | Methods | Needs |
|---|---:|---|
| construction / IO | 11 | BED, TSV, S3, fasta paths |
| interval algebra | 10 | a set-operations backend |
| geometry / resizing | 10 | nothing but the data model |
| plumbing | 8 | — |
| sequence | 5 | a fasta |
| splitting / labels | 5 | an annotated table |
| **cross-layer** | **5** | see below |
| fragment coverage | 4 | h5 handles |
| reduction | 2 | annotated sequence |
| TF motifs | 1 | JASPAR + a scoring model + GPU |

Sums to 61. **Counting rule** (stated so the table is checkable rather than
asserted): every `def` in the class body, including `__init__`, dunders,
`_private` helpers, `@property` and `@classmethod`. Recount with
`ast.parse` over the class body, not `dir()` — inherited pandas methods
would swamp it.

`SampleAndRegionDataFrame` adds 16, `DataFrameBase` 9, `SampleDataFrame` 4,
`FlDist` 4 — all re-measured 2026-09-26.

> **Recount, 2026-11-20** (same `ast.parse` rule, at `bdea9c9`):
> `RegionDataFrame` **41**, not the 44 quoted above; `SampleAndRegionDataFrame`
> 16, `DataFrameBase` 8, `SampleDataFrame` 3, and `FlDist` 4, now in
> `fldist.py`. The table above stays as the baseline the design was written
> against.

`region_lengths` is the one genuinely arguable placement. It is counted under
geometry, and it has to be: every other bucket is exactly accounted for
without it (plumbing is `_required_columns`, `__and__`, `concat`,
`equals_rdf`, `nrow`, `get_interval_dict`, `iter_regions`, `iter_region_row` —
exactly 8), so moving it would break the sum. Noted because a reviewer reading
"resize-related methods" naturally counts 9 and concludes the table is wrong.

The five cross-layer methods are named deliberately, because they are where a
naive layering breaks: `sort` (plumbing + ordering semantics), `lift_over`
(coordinate transformation, neither algebra nor geometry), `unique_regions`
(algebra + selection policy), `drop_overlapping_regions` and
`attach_blacklist_regions` (both perform an overlap join to produce an
annotation).

> **Reconciled 2026-12-04:** `drop_overlapping_regions` no longer exists. The
> interval-algebra extraction (`7856498`) removed it; its replacement is
> `intervals.overlap_indices(a, b, how="anti")`, pinned by
> `test_drop_overlapping_regions_replacement` in
> `test/test_interval_corner_cases.py`. The superseded
> `bias_correction/train.py` still calls it and is dead code.

Two consequences. Interval arithmetic — the most reusable and most testable
code here — could not be imported without the whole dependency stack. And
every new data source means another method on the class, so the class only
ever grows.

The first consequence is **fixed** for interval algebra:
[`interval_api_design.md`](../architecture/interval_api_design.md) extracted it to an
`intervals` module, removed `pybedtools` from the library, and took
`import fragmentomics_tools.dataframe` from 2,779 modules to 1,631. The second
consequence is what Phases 3-4 below address, and it is unchanged.

## Layers

1. **Data model** — contig/start/stop/strand plus `ref`.
2. **Interval algebra** — merge, overlap, subtract, resize, bin.
3. **Annotation** — adds columns derived from an external resource.
4. **Analysis** — splitting, balancing, reductions over annotated tables.

Reductions need no machinery of their own. `get_pfm` returns a `Pfm` domain
object that computes `pwm = freqs.mean(axis=0)`, entropy, information content,
logo heights, and `plot()`. That object is *constructed from* annotated
Series; it is not a layer. A chained `apply(...).agg(...)` does not reproduce
it and is not proposed as a replacement.

## Decisions

**Stay a `pandas.DataFrame` subclass.** `rdf.start` beats `rdf.df.start`, and
`_metadata` carries `ref`. The subclassing has been robust.

**Drop required-column validation.** `_required_columns` means three different
things: a tuple attribute on `DataFrameBase`, a computed `@property` on
`RegionDataFrame` concatenating `_additional_required_columns` with
`_critical_bed_columns`, and a plain list attribute on `SampleDataFrame`. It
is also unenforced: `DataFrameBase.__init__` skips the check entirely when
`data` is a `BlockManager`, which is every pandas-internal construction —
slicing, copy, join, groupby — and the check is an `assert`, so `python -O`
removes it too. `_metadata` stays.

**This does not retire the `tuple + list` trap, and the document should not be
read as claiming it does.** The trap lives in `_metadata` itself: it is a tuple
on `DataFrameBase` and a list on `SampleAndRegionDataFrame`, and pandas
concatenates the two during `concat`, where `tuple + list` raises. Dropping
`_required_columns` removes one site that exhibited the same shape; it leaves
`_metadata` exactly as it is. Normalising `_metadata` to a single type across
the hierarchy is the actual fix and is **not** in scope here — it is a
behaviour change to pickling and propagation that deserves its own pass. Until
then the invariant stands as documented in `CLAUDE.md`: base tuple, subclass
list, do not "tidy" either one.

Note this does not fix the root cause: the `_constructor` hack that bypasses
`__init__` will defeat *any* future invariant enforced there. Known limitation.

> **DONE, reconciled 2026-10-07.** `_required_columns`,
> `_additional_required_columns` and the `__init__` assert are gone;
> `groupby().first()`, `describe()` and `.T` now work. `_critical_bed_columns`
> survives and has quietly become the de-facto schema declaration —
> load-bearing in eight places (three construction sites, `bed_df`, both
> `reorder_columns`, `_standard_bed_columns`, and the attribute itself) with
> nothing stating that role.
>
> **Two consequences this section did not anticipate.**
>
> `bed_df`/`save_as_bed` selected their output columns from
> `_required_columns`, and SRDF never overrode `bed_df` — so
> `srdf.save_as_bed()` was emitting six tab-separated fields **including the
> h5 path**. It now selects `_critical_bed_columns`: RDF output unchanged, SRDF
> now writes BED6 (`contig, start, stop, name, score, strand`) without
> `sample_id` and `frag_h5`. That is a computed-output change and carries
> explicit owner approval.
>
> `DataFrameBase.reorder_columns` had **never worked** — the base attribute was
> a tuple and the method concatenated a list to it, so it raised `TypeError` on
> any plain `DataFrameBase`. But `RegionDataFrame` *did* work, because its
> `_required_columns` property returned a list. Removing the attribute
> therefore silently turned the RDF method into a no-op, with two live
> consumers (`public_data_resources/gencode.py`, and `ccres/catlas.py` in
> `biomarker-projects`) and no test. RDF now has its own explicit override and
> a test pinning the hoist. **The general lesson, which applies to every
> remaining phase: deleting an attribute requires asking "what reads this?"
> before asking "does the new code work?" — the second question is the one that
> gets asked by default, and only the first would have caught this.**

**Keep h5 handles in the column.** Storing `sample_id` with a
`sample_id -> handle` map elsewhere was rejected: it threads two objects
through every call site, and an explicit detach-for-serialization method is
needed regardless. The shared-handle close hazard stays documented on
`close_handles()`.

**Different refs must not mix. NEW, reconciled 2026-12-04.** Operations
between objects with different `ref`s are not allowed, and only `lift_over`
changes the ref (owner rule, 2026-12-04). The `RegionDataFrame` class
docstring states this and its known limits (`1cb184f`). `pd.concat` raises
via `RegionDataFrame.__finalize__` when `method="concat"` sees more than one
`ref` among the objects pandas is combining (`6412c20`); a plain
`DataFrame`/`Series` carries no `ref` and so never conflicts. On pandas 2.3,
`merge`, `join` and `pd.merge` build their result through `concat` and so
raise too, but with a message about `concat` rather than about themselves.
`combine_first` does **not** raise: on two frames with different refs it
silently keeps the LEFT frame's `ref`. A `pd.concat` whose *first* object is a
plain `DataFrame` also does not raise, because pandas builds a plain
`DataFrame` and the check never runs. These last two are documented, known
limits rather than fixes; fixing `combine_first` is explicitly deferred to
after the `version_2` -> `main` merge (owner, 2026-12-04). So the rule is
enforced only where pandas combines through `concat`: `update`, assigning a
column taken from a frame on another ref, and element-wise comparison across
refs do not raise either, and are deferred with `combine_first`. Every geometry
operation (`resize_regions`, `expand_regions`, `truncate_regions`,
`bin_regions_into_windows`, `center_on_summit`, `sort`, `unique_regions`)
keeps the frame's `ref` (`2ba26fd`); attaching fragment arrays checks the h5's
contig lengths against the frame's `ref` and raises on a mismatch
(`60d4640`); `Region.intersect` and `iter_region_row` carry `ref` through
(`6ee4f68`). **Public API addition in 2.0.0:** the check is not only at
attach time — `RegionFragmentArray.from_fragments_h5` gained
`check_ref=True`, so every direct per-region load is checked by default
(`load_fragment_arrays` checks once per h5 and passes `False`). That default
is what exposed the band-model preprocess building its regions without a
`ref` (review finding F2).

**`inplace=` to collapse `get_*`/`attach_*` pairs.** Consistent with
`center_on_summit`, which already takes it. Verified against pandas 3.0.6:
`inplace` is not deprecated and emits no warning; Copy-on-Write is permanently
enabled, so it is an API convenience, not a performance one. The only safe
implementation is the one `center_on_summit` already uses — now
`geometry.py:64`, `rdf = rdf if inplace else rdf.copy()`, since Phase 3 moved
it out of `dataframe.py` — not `return self.join(...)`, which always produces
a new object regardless of the flag.

> **Forward note, owner decision 2026-12-01.** `inplace` is being dropped
> from the whole geometry family (`center_on_summit`,
> `_resize_region_boundaries`, `expand_regions`, `truncate_regions`,
> `resize_regions`, and their methods) as part of the 4a-ii contract — no
> production caller ever passed `inplace=True`. **Not yet implemented:**
> `center_on_summit` still takes `inplace` today. Once 4a-ii lands, this
> section's appeal to `center_on_summit` as precedent for the
> *annotation-source* `inplace` convention above no longer holds on its own
> and needs to be re-argued, or the annotation-source `inplace=` convention
> dropped too.

## Annotation: composition, not a value protocol

**An annotation source takes an RDF and returns an RDF with columns added.**

```python
rdf = source.annotate(rdf, inplace=False)
```

Not `values_for(regions) -> Series`. The value-returning form cannot express
what the real annotations do:

- TF scoring emits **three** columns per TF (score, strand, offset)
- coverage tracks are 2-D (regions x positions), not a Series
- orientation differs per source, so no single return convention fits them all

Returning an RDF dissolves all three. The source owns its columns, its naming,
its orientation, and its parallelism.

**What the framework enforces, and how.** "Layer order" is not a runtime
system. It is: layer 2 modules may not import layer 3, and layer 3 may not
import layer 4. That is checkable by a lint rule (an import-linter contract in
CI) and by the fact that layer 2 has no external dependencies to reach for.
There is no scheduler, no dependency graph, no registry. If enforcement needs
more machinery than an import rule, the layering is wrong.

**Correction is not an annotation source, and does not pretend to be.**
`apply_fragment_weights` operates on a `RegionFragmentArray` pulled out of an
SRDF, and mutates that array's weights rather than adding columns. It does not
fit `annotate(rdf) -> rdf`, and forcing it to would either make the source
SRDF-aware — breaking layer 3's RDF-level abstraction — or hide its real
signature behind a shim. It stays a fragment-array operation invoked
explicitly. The design's claim is only that the *annotation* sources fit;
correction is named here so nobody discovers the mismatch mid-implementation
and hacks around it.

**Shared helpers, because the boilerplate is real.** Sources must not each
reinvent column attachment. The library provides the common cases:

- `attach_columns(rdf, mapping, inplace)` — the column-concat path every source
  ends in, including index alignment and collision detection
- `attach_prefixed(rdf, prefix, mapping, inplace)` — the multi-column case,
  e.g. `{tf}_max_motif_{score,strand,offset}`

A source that needs neither is free to build its frame directly. The helpers
are a library, not a base class.

**No new map helper. DECIDED.** `dataframe.py` already has *two* parallel-map
mechanisms — `DataFrameBase.parallel_apply` (fork-based, main-thread only,
supports lambdas because nothing is pickled) and `joblib.Parallel`, used by
`overlaps_with_beds`, `bases_overlap_with_beds`,
`get_fragment_coverage_track`, and `get_fragment_coverage_sum`. Their
semantics differ: joblib's default loky backend spawns, `parallel_apply`
forks, and only the fork path carries the main-thread restriction. A third
would leave callers picking whichever is nearest.

The intended direction is the opposite: **consolidate joblib onto
`parallel_apply`**, leaving one map. Scope TBD — it touches the fork-safety
rules, so it is not free.

> **The call-site list above is stale, reconciled 2026-11-20.** None of the
> four named methods still exists: the interval-API work removed them with the
> algebra and fragment-coverage buckets. `dataframe.py` still runs
> `from joblib import delayed, Parallel` at line 22 but calls neither. The
> only live `joblib.Parallel` call in the package is
> `public_data_resources/chromhmm.py:233`. The owner's ruling on the
> consolidation stands, recorded in `HANDOFF_NEXT.md`: collapse the two helpers
> and keep `fork`. Its scope needs re-measuring against the code as it is now.
> **Scheduled for after the `version_2` -> `main` merge (owner, 2026-12-04),**
> alongside 4b, a fix for `combine_first` across refs, and profiling
> `subset_by_region`.

**What is actually missing is a reduction helper, not a map.** `get_pfm`
hand-rolls the reduce: it requires uniform region lengths, then stacks
per-region arrays and aggregates along the region axis. That pattern — stack
a Series of equal-shaped arrays, reduce across regions — is the one piece of
plumbing every aggregation needs and none of them share. The naive
`Series.agg(sum)` over object dtype is not it; the real body is
`np.stack(...).sum(axis=0)`, and the uniform-length precondition `get_pfm`
checks by hand is exactly what `np.stack` enforces. One tested helper for
that, and `Pfm` becomes a thin domain object constructed from its output.

## Orientation: three patterns, not one

A single `positional` flag plus `reverse(values)` cannot express this — the
three existing implementations are genuinely different problems:

| Case | Where | Pattern |
|---|---|---|
| sequence / one-hot | `region.py` — `one_hot[::-1, ::-1].T` | caller-decided flag, applied on output |
| fragment arrays | `reverse_strand()` / `make_data_direction_match_strand()`; `from_fragments_h5` **never** flips | applied by the **consumer**, after the query |
| correction | `background_model/band_model/correction.py` asserts `not rfa.is_flipped` | **refuses** oriented input; consumer orients afterwards |

> **Fragment-array row SUPERSEDED, 2026-10-07.** It read "`from_fragments_h5`
> sets `is_flipped` — applied at **construction**, not query". Construction-time
> autoflip was removed on `main` that day (`7c8eb55`, released in v1.5.0).
> `from_fragments_h5` now returns forward genomic order with `is_flipped=False`
> whatever `region.strand` is. Its docstring records the history. Fragment
> arrays therefore follow the same pattern as correction expects: the data
> stays unoriented until a consumer orients it.

The third cannot be expressed as "reverse the output." Correction operates in
the forward genomic frame by design and requires the caller to query
strandless, correct, then orient at the aggregation layer. A framework that
auto-flipped for minus-strand regions would feed correction exactly the input
it refuses: `apply_fragment_weights` asserts
`region.strand in {None, ".", "+"}` (`correction.py:188`) and
`not rfa.is_flipped` (`:197`). CLAUDE.md's Known traps record the rule.

Under composition this stops needing a framework mechanism at all: each source
orients its own output, and correction simply does not. What the library owes
is one shared, tested implementation of *how* — reverse-complement for
sequence, axis reversal plus track permutation for profiles — not a policy
about *when*.

## `SampleAndRegionDataFrame` — the hardest problem

SRDF overrides four layer-2 geometry methods (`expand_regions`,
`resize_regions`, `_resize_region_boundaries`, `bin_regions_into_windows`) so
that resizing a region also resizes its fragment arrays. That is layer 2 and
layer 3 fused by necessity: the geometry is meaningless if the attached
fragment data does not follow it.

**DECIDED: geometry callbacks.** Fragment arrays become an annotation that
declares a geometry response — the source supplies `on_resize(...)`, and
layer 2 invokes it for any attached annotation that declares one. Layer 2
never learns what a fragment array is; it only knows that some annotations
care when coordinates move.

Rationale: the overhead is small, and the resize logic belongs *with* the
fragment array rather than inside the geometry methods. It also generalises
— any future annotation whose values are positional (a coverage track, a
per-base score) needs the same hook, and today would need the same copy-paste
into the same four methods.

The rejected alternatives, recorded so they are not re-proposed:

- **Keep the overrides.** Honest about the coupling, but leaves layer 2
  importing layer 3 concepts, and the next positional annotation repeats it.
- **Forbid resizing after attachment.** Closer to current reality than it
  sounds — `expand_regions` on an SRDF with fragments already raises
  `ValueError` — but shrinking via `resize_regions` is legitimate, so a
  blanket ban is too strict.
- **Load fragment arrays lazily.** Removes the coupling by removing the
  stored state, but pays repeated h5 I/O on every access.

**`on_resize` receives the new coordinates, nothing more.** One-to-many
operations like `bin_regions_into_windows` do not require the old frame: the
row multiplication happens in the frame operation itself — the join duplicates
each parent's annotation onto every output row — so by the time the hook runs
it is a plain per-row call needing only that row's new region. The existing
SRDF override is already written this way:
`record.fragment_array.subset_by_region(region)`, with `region` being the new
one.

The real constraint is different: **the hook must be able to refuse.**
`subset_by_region` can only narrow a fragment array; widening requires going
back to the h5. The current override encodes this by rejecting `full` mode
up front when fragment arrays are attached. So the protocol needs a way for
an annotation to say "I cannot follow this transform" and have layer 2 raise
with a useful message, rather than silently producing wrong data. A
`shrink_only` declaration plus a clear error is enough; nothing richer is
needed.

> **OPEN at the time this was written, 2026-11-20. RESOLVED by owner ruling,
> 2026-12-01 — see "The API — DECIDED" below for the approved contract.
> The analysis in this box is kept because it is the reasoning that produced
> that contract, not because the mechanism it proposes was the one adopted.**
> The annotation's boolean says *"I cannot widen"*. It cannot say whether a
> **given call** widens. That is a property of the operation and often of
> the data. The overrides encode **four** refusal shapes:
>
> | Method | Refuses when (arrays attached) |
> |---|---|
> | `expand_regions` | always |
> | `resize_regions(new_size)` | `(self.region_lengths < new_size).any()`, which is **data-dependent** |
> | `bin_regions_into_windows(mode=)` | `mode not in ("exact", "valid")` — **stale: `mode` was deleted 2026-12-01 (`94de686`); the method now takes `window_size` and an optional `stride` only, and always tiles inside the region** |
> | `truncate_regions` / `_resize_region_boundaries` | **never**: no refusal exists, and they rely on their callers |
>
> The three geometry cases become one predicate if widening means *"does any
> output row request coordinates outside its input row's span?"* rather than
> *"is the new length greater?"*. That predicate is exactly the **structural
> containment check** the owner approved: `new.start >= old.start and
> new.stop <= old.stop` per output row, parent looked up by index. All of
> this is computable on the OLD frame, which rule 2 below requires.
>
> **The mode-based check was not equivalent to that predicate, and the gap
> was a real defect — FIXED, 2026-12-01 (`b72bf36`, `94de686`).** Each
> window's stop was extended by `window_size - stride`. With `mode="exact"`
> and `stride < window_size`, the last windows therefore overhung the
> region's stop. Measured on a 1000-bp region with `window_size=200,
> stride=100`: the override accepted `"exact"`, and `subset_by_region` then
> failed on its bare `assert right_amt >= 0`. Under `python -O` the assert
> was stripped; the override then returned a row at `1900-2100` whose array
> covered `1900-2000`, with no error. The frozen reference did not exercise
> this: its only `exact` transform is `bin_256_exact`, where
> `stride == window_size`. The span predicate refuses this case; the mode
> check did not. The reverse also held: `"full"` did not widen when the
> length was already a multiple of `stride` and `stride == window_size`, so
> the mode check also refused some calls that were safe.
>
> **The fix (`b72bf36`) stopped the window range early** — `(L - W) // S +
> 1` windows, not more — and **`mode` itself was then deleted (`94de686`)**:
> `bin_regions_into_windows` now takes `window_size` and an optional
> `stride` only, and raises `ValueError` (not `assert`, so `python -O`
> keeps it) when `window_size % stride`, `length % stride`, or
> `length < window_size` fails, naming the row and the migration
> `resize_regions(stride * (region_lengths // stride))`. **That migration is
> NOT identical to the deleted `mode="valid"` trim** — the function's
> docstring states the exact divergence, which depends on the parity of both
> the input and trimmed lengths and on strand, and is on purpose: the new
> trim centres in 5'->3' space so reverse-complement-equivalent sites line
> up, where the old rule computed its offset without consulting strand.
> `mode="full"` had no replacement; it was confirmed dead (one in-repo use,
> in a test). Every tool surveyed for comparison — `bedtools`, `pybedtools`,
> `bioframe.binnify`, `GenomicRanges`, numpy/torch/skimage, pyranges —
> truncates, drops, or is internally inconsistent on this point; this
> library errors instead because every consumer here feeds fixed-size model
> inputs and none wants a partial window. That divergence is recorded in the
> function's own docstring.
>
> The hook's own widening refusal was also a bare assert and has since been
> fixed the same way (`3737d50`, 2026-12-01): `subset_by_region`'s left/right
> trim checks now `raise ValueError` naming the offending trim, so
> `python -O` keeps them; before the fix, a widening request against a
> narrower array silently returned the array unchanged. `test_widening_is_refused`
> now asserts `pytest.raises(ValueError, ...)` directly rather than pinning
> a strict `xfail(raises=AssertionError)`.
>
> **SUPERSEDED, 2026-12-01.** The recommendation that used to follow here —
> keep `shrink_only` a plain `ClassVar[bool]` and have layer 2 compute a
> per-operation `widens` flag — was not what the owner approved. The
> approved mechanism needs no per-operation flag at all: layer 2 compares
> each output row's new coordinates against its parent row's old ones, which
> is a fact about the two rows, not about which method produced them.
> `shrink_only` is renamed `can_widen` (sense inverted, default `False`) and
> stays a plain `ClassVar[bool]`, read the same way rule 2 below describes.
> See "The API — DECIDED" for the full, approved contract.

Call sites for the hook are the four methods SRDF currently overrides:
`expand_regions`, `resize_regions`, `_resize_region_boundaries`,
`bin_regions_into_windows`.

> **The list above is INCOMPLETE. Reconciled 2026-11-20.**
>
> - **`truncate_regions` is a fifth entry point.** It has no SRDF override. It
>   reaches the coupling through the polymorphic `_resize_region_boundaries`.
> - **Two methods move coordinates and have no SRDF override at all:**
>   `center_on_summit` (`geometry.py:58`, delegated from `dataframe.py:554`),
>   and the re-centring at the end of `center_regions_on_tf_motif`
>   (`dataframe.py:684-687`), which also rewrites `strand`. Attached arrays
>   stay at their old extent with no error. Measured on a synthetic SRDF: a
>   row at `1000-2000` with `summit=1700` moved to `1200-2200`, and its array
>   stayed at `1000-2000`. Re-measured 2026-12-04 at `1cb184f`: all 6 rows of
>   a mixed SRDF moved and all 6 arrays stayed behind.
>   **RULED, owner decision 2026-12-04: both go through the 4a-ii layer-2
>   path** — the same structural containment check as the other five entry
>   points, so 4a-ii has **seven**. A centring move that leaves a row's old
>   span is refused, and the error names the remedy: detach the arrays,
>   centre, re-attach. No new mechanism. "Still open" below still defers
>   *where* the motif method lives; that is a separate question.
>   *Implementation requirement for 4a-ii (checked 2026-12-04 at
>   `1cb184f`):* the motif re-centring also rewrites `strand`
>   (`dataframe.py`, `self["strand"] = "+"` then `"-"` where
>   `tf_on_rev_strand`), which the coordinate containment check does not
>   see. `subset_by_region` already handles it through `Region.intersect`,
>   **provided the hook receives the new row's strand**: a `+`/`-` flip makes
>   `intersect` return `None`, so the subset raises; a strandless array takes
>   the new row's strand; a same-strand window keeps it. So 4a-ii must build
>   each row's new region with its strand (as `iter_regions` does, unlike
>   `iter_region_row`), and test a strand-flipping motif move on an SRDF
>   with arrays attached.
> - **The coupling arrives by two routes, not one.** `expand_regions` and
>   `truncate_regions` reach it through `self._resize_region_boundaries`, so
>   the SRDF override of that method does the subsetting. `resize_regions` and
>   `bin_regions_into_windows` subset in their own overrides, because the
>   geometry free functions never call back into a method. 4a-ii has to
>   replace both routes.
>
> **The structural containment check approved 2026-12-01 applies uniformly to
> all seven entry points above** — the four overridden methods,
> `truncate_regions`, and (owner decision 2026-12-04) `center_on_summit` and
> `center_regions_on_tf_motif`. It is a fact about the input and output row,
> not about which method produced them, so none of them needs a special case.

**The API — DECIDED.** A runtime-checkable `Protocol`, not an ABC and not a
registry. Annotations are plain objects stored in a column; a `Protocol` lets
layer 2 ask `isinstance(value, PositionalAnnotation)` without the annotation
inheriting from anything layer 2 owns, which is the whole point of the
decoupling.

```python
@runtime_checkable
class PositionalAnnotation(Protocol):
    # Declared as a class attribute, read BEFORE any row is touched.
    shrink_only: ClassVar[bool]

    def on_resize(self, region: Region) -> "PositionalAnnotation":
        """Return this annotation transformed onto `region`.

        `region` is the NEW region for this row. Must not mutate self;
        returns a new annotation (RegionFragmentArray.subset_by_region
        already has exactly this shape and signature).
        """
```

> **Contract APPROVED by the owner, 2026-12-01 — not yet implemented in the
> code block above.** The code as written in `fragmentomics_tools/annotation.py`
> at the time of this reconciliation still reads `shrink_only`, matching the
> sketch above. The owner's approval renames it `can_widen`, with the sense
> **inverted** (default `False`), and replaces the per-method "does this
> widen?" predicate with one shared, structural check: layer 2 does
> snapshot -> compute -> discover -> **containment check**
> (`new.start >= old.start and new.stop <= old.stop` per output row, parent
> looked up by index) -> refuse -> hook. This needs no per-operation
> knowledge of what any geometry method does, so it cannot go stale the way
> the mode-based check above already had. Until 4a-ii lands, `shrink_only`
> and the per-method dispatch are the code that runs.

Four rules govern how layer 2 applies it:

1. **Discovery.** Layer 2 scans object-dtype columns once per operation and
   collects those whose values satisfy the protocol. Columns that do not are
   carried through untouched.
2. **Refusal happens up front, not per row.** Before transforming anything,
   layer 2 compares the requested transform against each annotation's
   `shrink_only` (`can_widen` once 4a-ii lands). If any annotation declares
   it cannot widen and the transform can, it raises immediately, naming the
   column and the method. **Resolved, owner decision 2026-12-01:** "can
   widen" is the structural containment check described above, not a
   per-operation predicate computed by each geometry method. This matches
   today's behaviour — `expand_regions` on an SRDF with fragments raises
   before doing work — and it matters because a per-row check would leave
   the frame half-transformed when row 5000 refuses.
3. **Ordering is not a concern, because hooks may not observe each other.**
   Each `on_resize` sees only its own value and the new region. Annotations
   are therefore independent by construction and may be applied in any order,
   including in parallel. This is the cheapest available answer to the
   reviewer's hook-ordering risk: forbid the interdependence rather than
   specify a resolution order for it.
4. **One-to-many is already handled by the frame op.** `bin_regions_into_windows`
   duplicates the parent row onto every output row first; the hook then runs
   per output row. No fan-out logic lives in the protocol.

`shrink_only` is a `ClassVar` rather than a method so that rule 2 can be
evaluated without instantiating or touching data. `RegionFragmentArray` sets
it `True`; a future per-base score track that can pad with zeros would set it
`False` and need no other change. **Once 4a-ii lands this becomes `can_widen`,
inverted: `RegionFragmentArray` sets it `False`, and the pad-with-zeros track
would set it `True`.**

> **The protocol EXISTS; nothing applies it yet. Reconciled 2026-11-20.**
> Phase 4a-i (`91f5c32`) added `fragmentomics_tools/annotation.py`, which
> imports nothing beyond `typing`. `RegionFragmentArray` satisfies the protocol
> structurally, with `shrink_only = True` and `on_resize` delegating to
> `subset_by_region`. Two details differ from the sketch above. `on_resize`
> **may return `self`** when nothing changes, so callers must not rely on a
> distinct object. Its stated preconditions are that the new region lies
> inside the old one and that strand and `ref` match. Because the protocol has
> a non-method member, `issubclass` raises `TypeError`, so discovery (rule 1)
> must use `isinstance` on values. `on_resize` also **refuses an array with
> `is_flipped=True`** (P1, under Phase 4 below). The four SRDF overrides are
> still the code that runs. **Status as of this reconciliation, 2026-12-04:
> unchanged — 4a-ii, which replaces the overrides with this protocol via the
> approved `can_widen`/containment mechanism, has not started.**

**`lift_over` is a third category.** SRDF now **refuses** to lift a frame with
fragment arrays attached. Before that guard, the base implementation made no
reference to `fragment_array`, so lifting produced new-assembly coordinates
with old-assembly fragments still attached — no error, no warning. The guard
stops the corruption but does not answer what lifting an annotated frame
*should* do, which is what this section decides.

It fits neither `on_resize` nor a positional `on_move`, because both assume
the annotation survives and needs adjusting. Liftover changes the coordinate
*system*: fragments were aligned to the old reference, sequence came from the
old reference, and anything derived from those is invalid rather than
shifted. It also fails per region (`pd.NA` since I20), can flip strand, and
can split one region into several — none of which a transform hook models.

This document previously concluded that the safe semantics are
**invalidation** — `lift_over` drops every derived annotation and the caller
re-attaches against the new assembly, generalising the fragment-array-only
refusal and turning a hard error into a defined operation.

> **SUPERSEDED by owner decision, 2026-10-07. Do not implement the paragraph
> above.**
>
> **`lift_over` is removed from Phase 4 and becomes a phase of its own, and it
> needs a new design before any code.** The target is that liftover should
> **actually lift the fragment arrays** where that is required, rather than
> discarding them.
>
> The reasoning that invalidation is "safe" does not survive contact with that
> target. Invalidation is safe for *correctness* — it cannot produce
> new-assembly coordinates beside old-assembly fragments — but it is not safe
> for the *caller*, who loses data that was expensive to attach and is
> sometimes reconstructible only by going back to the h5. Two options were put
> to the owner, invalidate-silently and invalidate-with-a-warning, and both
> were rejected on the grounds that they differ only in whether the loss is
> announced. A warning does not make discarded data less discarded.
>
> **Interim contract, in force until that phase is designed: liftover is
> restricted to `RegionDataFrame`.** The SRDF refusal stays exactly as it is
> and is now the documented contract rather than a stopgap awaiting
> replacement. A caller holding an annotated frame detaches explicitly before
> lifting.
>
> What the new design has to work out, none of which this section answers:
> whether a fragment array can be lifted at all when a region splits into
> several or flips strand; what happens to the regions where liftover returns
> `pd.NA`; whether lifting is done from the array in memory or by re-querying
> the h5 against the new assembly; and whether sequence-derived annotations
> (one-hot, GC) are liftable in principle or genuinely must be recomputed.

> **2.0.0: refuse. 2.1+: lift. Owner decisions 2026-12-01.** For 2.0.0,
> `lift_over` **refuses** whenever any positional annotation is attached,
> generalising the refusal above (which the code currently keys on
> `has_fragment_array` specifically) to the same discovery mechanism as "The
> API — DECIDED" above. **Not yet implemented:** the SRDF still refuses only
> on `has_fragment_array` until 4a-ii lands.
>
> **Fragment-array liftover is a real feature for 2.1+, not 2.0.0**, so the
> tag is not gated on it. The facts that forced it: re-aligning to a new
> reference is usually not possible, so lifting fragments is the practical
> route; and most liftovers are 1-1 shifts. Such a lift is nearly free,
> because fragment coordinates are local (`starts_0`) and genomic ones are
> derived from `region` and never cached: a length-preserving lift is
> `fa._replace(region=lifted_region)`. The contract decided for 2.1+:
> same length and same strand carries the array unchanged; a strand flip in
> the chain mapping raises (an exception with context, not a log line);
> `gc` carries; an array with methylation set refuses, because there is no
> liftover path for it; length-changing lifts are research pending; the
> assembly is validated only at attach time, and a lifted array is trusted
> thereafter. `is_flipped` is orthogonal to a chain strand flip — it is the
> array's internal layout, and `_replace` carries it unchanged.

## Interval algebra — specified separately

The interval-algebra surface of layer 2 is large enough to stand alone and is
specified in [`interval_api_design.md`](../architecture/interval_api_design.md): the five
functions that replace the thirteen `bedtools`-backed methods, the removal of
`pybedtools` in favour of `bioframe`, and the phases which deliver them.

That document is a prerequisite for this one. What remains here is the layering
itself — the annotation protocol, orientation, the
`SampleAndRegionDataFrame` geometry problem, module layout, and Phases 3-4.

## What a call site looks like

Concretely, for one annotation, before and after:

```python
# now
rdf.attach_sequence()                       # fasta resolved internally from ref
rdf.attach_one_hot_encoded_sequence()

# after
seq = SequenceSource(rdf.get_fasta_path())
rdf = seq.annotate(rdf)                     # adds "sequence"
rdf = OneHotSource(seq).annotate(rdf)       # adds "one_hot", reuses the fasta handle
```

The resource becomes a constructor argument instead of being resolved inside
the method, which is what makes a fake source possible in tests. Convenience
wrappers on `RegionDataFrame` may keep the one-line form where it is worth it;
they delegate rather than implement.

## Testability

A fake source with no external resource makes orientation, batching, and
column-attachment testable without a fasta, an h5, or JASPAR. None of that is
reachable today.

## Module layout — DECIDED

**Layer 2 lives in an `intervals` module of free functions**, with
`RegionDataFrame` methods delegating to it. This is the only arrangement that
makes the algebra importable without the class, which is the point of the
layering. The methods stay for ergonomics.

The module is created by Phase 1 in
[`interval_api_design.md`](../architecture/interval_api_design.md), which puts the five
interval functions there. Phase 3 moves the *rest* of layer 2 — geometry,
resizing, binning — in alongside them.

**`FlDist` moves out of `dataframe.py`.** It is the only non-DataFrame class
in the file, is four methods, is constructed *from* a `SampleDataFrame`
without being one, and is the only thing here that has never produced a
propagation bug. The move is import-path churn for `biomarker/flgc`, nothing
semantic.

**`SampleDataFrame` keeps its identity, and the duplication question
resolves itself.** Sample-ness was declared twice — SRDF's
`_additional_required_columns` and SDF's `_required_columns`, both
`["sample_id", "frag_h5"]`. Dropping required-column validation removes both
declarations, so the duplication disappears without a mixin. What remains is
a thin six-method class representing a samples table with no regions, which
is a genuinely different shape from SRDF. Not restructured on this pass.

**The `joblib` -> `parallel_apply` consolidation is a later phase**, not part
of this work. It touches the fork-safety rules just landed (main-thread
guard, tqdm monitor handling), and joblib's loky backend spawns where
`parallel_apply` forks — so each of the four call sites changes semantics,
not just syntax. It is not a precondition for anything here. (2026-11-20:
those four call sites no longer exist; see the note under "No new map
helper". 2026-12-04: scheduled for after the `version_2` -> `main` merge,
alongside 4b, the `combine_first` ref fix, and the `subset_by_region`
profiling.)

## Phasing — DECIDED

All of this happens in a worktree, not on `main`.

**The interval-API phases are specified in
[`interval_api_design.md`](../architecture/interval_api_design.md)** — differential fixtures,
then the API built directly on `bioframe`, then the `bedtools` equivalence
document and its tests. **Those are complete.** Nothing below could start
until the `intervals` module existed.

### Phase 3 — remaining layer-2 extraction

Geometry, resizing and binning move out alongside `intervals`, with
`RegionDataFrame` delegating. `FlDist` moves out of `dataframe.py`.

Methods in scope, nine of them:

```
center_on_summit        expand_regions        resize_regions
region_lengths          truncate_regions      bin_regions_into_windows
_resize_region_boundaries   _error_on_invalid_new_starts/_stops   _valid_regions_mask
```

The last four are internals. They move with the public methods but stay
private to the new module; they are not part of its API.

Follow the pattern Phase 1 established, which is what makes this mechanical
rather than novel:

- Free functions taking and returning frames, in a module that does **not**
  import `dataframe.py`. The whole benefit is that layer 2 is importable
  without the dependency stack, and an import of `dataframe` to get a type
  annotation forfeits it.
- `RegionDataFrame` keeps thin delegating methods, so call sites do not change.
- Positions, not index labels, in anything that identifies rows. The index is
  not a row identity in this library — `bin_regions_into_windows` emits N rows
  all carrying the parent region's label, which is why `intervals` returns
  `a_pos`.
- Measure `import fragmentomics_tools.dataframe` before and after. Phase 1
  took it from 2,779 modules to 1,631; Phase 3 must not give that back.

**Three choices this design does not make.** The target module name
(`geometry.py` alongside `intervals.py`, or folding into `intervals.py` since
resizing is interval arithmetic). `FlDist`'s destination — its own module, or
`fragment_array/`, given it is a fragment-length distribution. And whether
`region_lengths` is geometry or plumbing; it is counted under geometry above
only because every other bucket is exactly accounted for without it.

> **PHASE 3 IS COMPLETE.** Reconciled 2026-10-07.
>
> The three open choices were settled as: **`geometry.py`** alongside
> `intervals.py` (the split holds because `intervals` returns index arrays
> while `geometry` returns frames); **`fldist.py`** at the package root, not
> under `fragment_array/`, because `FlDist.init_from_sdf` takes a
> `SampleDataFrame` and has no dependency on the fragment-array package, so
> placing it there would imply a coupling the code does not have; and
> **`region_lengths` is geometry** — it is `stop - start`, and it is consumed
> as a precondition by `truncate_regions`.
>
> Import weight held: **1,631 → 1,633 modules**, the +2 being the two new
> modules themselves, so Phase 1's reduction from 2,779 stayed bought. The
> no-`dataframe`-import constraint was verified by execution rather than by
> reading the import list — `geometry` and `fldist` both import with
> `fragmentomics_tools.dataframe` blocked by a `sys.meta_path` hook, which also
> rules out transitive paths.
>
> **One constraint this section did not anticipate, and it is the important
> part.** `expand_regions` and `truncate_regions` **cannot** be thin
> delegators. They dispatch through `self._resize_region_boundaries()`, which
> is polymorphic: when `self` is an SRDF, the override runs and resizes the
> attached fragment arrays. A delegator calling the `geometry` free function
> directly bypasses that override, leaving arrays at their old extent while the
> region shrinks — **silently**. Those two methods therefore keep their own
> dispatch, and only their *validation* is shared with the free functions
> (`check_nonneg_resize_amounts`, `check_truncation_fits` in `geometry.py`).
>
> The `geometry.expand_regions` / `geometry.truncate_regions` free functions
> are a live hazard for the same reason and say so in their docstrings: called
> directly on an SRDF they skip the coupling. For `expand_regions` the bypass
> is worse than losing coupling, because the SRDF method *refuses* outright
> when arrays are attached — so the free function silently produces what the
> method deliberately rejects. `test_bypass_leaves_fragment_arrays_stale` pins
> the difference.
>
> **A measurement worth carrying into Phase 4's review.** Reverting the
> extraction while keeping all tests gave `3 failed / 615 passed` — the only
> new failure being the bypass test, and only because it imports the deleted
> module. **All 612 pre-existing tests passed unchanged against the
> pre-extraction code.** The suite exercises the *method* API, which both trees
> satisfy identically, so it was blind to the entire 448-line extraction.
> Suite parity is therefore not evidence that a refactor of this shape is
> behaviour-preserving, and Phase 4's review must not treat it as such.

### Phase 4 — annotation protocol

> **Status, reconciled 2026-12-04.** 4a-i is **done**. 4a-ii's contract is
> **approved** (owner, 2026-12-01 — see "The API — DECIDED" above: `can_widen`
> replacing `shrink_only`, a structural containment check replacing the
> per-method predicate, `inplace` dropped from the whole geometry family, and
> `lift_over` refusing on any positional annotation rather than only
> fragment arrays) but **not yet implemented**:
> `fragmentomics_tools/annotation.py` still defines `shrink_only`, not
> `can_widen`, `center_on_summit` still accepts `inplace`, and the four SRDF
> overrides are still the code that runs. 4a-ii is next. **4b is deferred to
> after the `version_2` -> `main` merge** (owner, 2026-12-04), alongside the
> `joblib` consolidation, a fix for `combine_first` across refs, and
> profiling `subset_by_region`. The live operational record is
> `HANDOFF_NEXT.md`, "Phase 4 decisions".

Sources, and `on_resize` with `shrink_only`. The protocol itself is specified
above under "Annotation: composition, not a value protocol" and
"`SampleAndRegionDataFrame` — the hardest problem"; this phase implements that
specification rather than adding to it.

> **SCOPE REDUCED, owner decision 2026-10-07.** `lift_over` is **no longer
> part of this phase**. It becomes its own phase and needs a fresh design
> first — see the superseded invalidation paragraph under
> "`SampleAndRegionDataFrame` — the hardest problem". Phase 4 is now annotation
> sources plus the resize hook, nothing else. Until the lift_over phase is
> designed, liftover stays restricted to `RegionDataFrame` and the SRDF
> refusal is the documented contract.

> **Partially superseded, owner decisions 2026-12-01.** `lift_over` is back in
> scope for 4a-ii, but only as a refusal: the fragment-array-specific guard
> generalises to refusing on any positional annotation (see "`lift_over` is
> a third category" above). Actually lifting fragment arrays is a 2.1+
> feature with an agreed contract, recorded in the same section.

> **PHASE 4 CUT INTO THREE, owner decision 2026-10-08.** Recorded here
> 2026-11-20. Until then it was recorded only in `HANDOFF_NEXT.md`, which
> remains the operational record.
>
> | Piece | Content | State |
> |---|---|---|
> | **4b** | Annotation-source helpers: `attach_columns`, `attach_prefixed`, the `get_pfm` stack-reduce, the shared orientation implementations | **DEFERRED to after the `version_2` -> `main` merge** (owner, 2026-12-04), alongside the `joblib` consolidation, the `combine_first` ref fix, and `subset_by_region` profiling. Nothing in 4a needs it |
> | **4a-i** | Define `PositionalAnnotation`. `RegionFragmentArray` satisfies it. **The four SRDF overrides stay in place and stay the code that runs** | **DONE**: `91f5c32`, `83094df`, `fa1a5e3`, `8ca9232`, `ad8d6f3` |
> | **4a-ii** | Flip layer 2 to discovery, up-front refusal and the per-row hook. **Delete the four overrides** | **Contract APPROVED, owner, 2026-12-01** — `can_widen`, structural containment check, `inplace` dropped from the geometry family, `lift_over` generalised. **2026-12-04:** `center_on_summit` and `center_regions_on_tf_motif` go through the same check (seven entry points). **Implementation not started** as of this reconciliation (2026-12-04) |
>
> **Why 4a splits there. The reason is not diff size.** 4a-i is the only
> window in which a *differential* test can exist. While the overrides still
> run, they are the reference implementation, and 4a-ii deletes them. The
> precedent is measured, in the Phase 3 note above. Phase 3's whole 448-line
> extraction was reverted with all tests kept, and **all 612 pre-existing
> tests still passed**, because the suite exercises the method API that both
> trees satisfy identically. Suite parity is not evidence that a refactor of
> this shape preserves behaviour.
>
> **The reference is frozen as DATA, because the code reference will not
> survive** (`ad8d6f3`). `test/fixtures/srdf_differential_manifest.tsv` had
> **919 rows**: input provenance, a field-list row, 900 per-row data rows for
> 8 transforms × 5 datasets (`plain`, `weighted`, `reindexed`, `oriented`,
> `hg19`), and 16 refusal rows. It was captured from the **override** path.
> Each digest covers **every** `RegionFragmentArray.__init__` field except the
> `validate_data` switch, plus `_default_fields` and the dense pileup. The
> field list comes from `inspect.signature`; nobody keeps it by hand. Both
> paths are asserted against the manifest (`TestSrdfFrozenReference`). `status`
> is a comparison key. `TestSrdfManifestIntegrity` holds 7 structural guards.
> One of them fails when a constructor field is added and nobody has
> re-captured the reference on purpose.
>
> **The manifest is now 911 rows, 4 datasets, reconciled 2026-12-04.** The
> `hg19` dataset is retired (`60d4640`): exactly its 8 `hg19`/`refused` rows
> are gone, all other rows byte-identical (diff-verified, plus an
> independent scratch re-capture, sha256 `2de705c2...`). See "The hg19
> divergence" under this phase, below, for why.
>
> The data had to replace the live differential
> (`TestOnResizeMatchesSrdfOverrides`), which cannot outlive 4a-ii. Its
> opening `assert any(stale)` requires the layer-2 free function *not* to
> resize the arrays, and 4a-ii makes that false by construction. The frozen
> reference was verified to discriminate at 1e-6: a relative weight
> perturbation of `1.000001` fails the hook assertion while the override path
> still matches. `orientation_manifest.tsv` could not serve as the fallback.
> It covers two of the eight transforms, `resize_1024` and `bin_512_valid`
> (the first also on a reindexed frame). Its SRDF rows use `rfa_digest`, which
> hashes no weights, gc or methyl.
>
> **Why the field list is derived:** a hand-kept list caused a real gap. The
> first differential's list omitted `gc` and all four methyl arrays, and three
> independent mutants on those fields passed it 24/24. Deriving the list from the signature killed all three. This
> is the same field-by-field drift that produced the autoflip defects (below),
> this time inside a test.

**Build fragment arrays first.** They are the only existing annotation that
already needs `on_resize` — the four SRDF geometry overrides exist precisely
because resizing a region must resize its attached fragment data. Every other
candidate source (sequence, one-hot, TF scoring) is positionally inert or
produces new geometry, so none of them exercises the hook. Migrating
`RegionFragmentArray` to `PositionalAnnotation` is the real test of whether the
protocol works.

**This phase carries the project's most expensive trap, which is
orientation.** The current contract, reconciled 2026-12-04:

- `from_fragments_h5` **never flips**. It always returns forward genomic order
  with `is_flipped=False`, whatever `region.strand` is.
- Orientation belongs to the consumer, through `reverse_strand()` or
  `make_data_direction_match_strand()`. `reverse_strand()` is the single
  implementation. It reverses `weights`, gc and the methyl arrays, and it both
  swaps and reorders `fragment_strands`. `RegionFragmentArray`'s override also
  flips `region.strand`. It leaves `region`'s coordinates genomic, so on a
  flipped array local index 0 is the genomic *right* edge.
- `Region.midpoint` and `RegionFragmentArray.midpoint_0` are **strand-aware**
  (owner rule D14, applied 2026-12-02 through 2026-12-04): the oriented base
  sits at 5'->3' index `length // 2` on every strand. Plus/strandless rows
  and odd-length minus rows are unchanged; even-length minus rows move by 1
  bp (`eb0a8ce`). `midpoint_0` additionally returns the index, in the
  array's **own data order**, of the D14 site defined by the region's
  **pre-flip** strand: `region.midpoint - region.start` while unflipped, and
  `region.stop - 1 - region.flip_strand().midpoint` once `reverse_strand()`
  has flipped it. `reverse_strand()` keeps the coordinates genomic but
  **also flips the strand label**, and because `midpoint` is strand-aware
  that relabel moves it one base on even lengths; `flip_strand()` undoes
  the relabel. An oriented minus-strand site therefore sits at
  `midpoint_0 == L // 2`, as D14 requires (owner ruling 2026-12-04, after
  review finding F1 showed that `615adc3`'s `stop - 1 - midpoint` read the
  flipped label and was one base off on even-length stranded arrays) — the
  same frame mismatch `subset_by_region` has to guard against, below.
- Correction refuses oriented input on purpose (see "Orientation: three
  patterns, not one").
- Subsetting refuses oriented input too (P1, below). **Subset first, orient
  afterwards**, never the reverse.

There are **no unfixed orientation defects** in `from_fragments_h5`.

**The real-data baseline this phase asked for now EXISTS, and it was built
before Phase 3 rather than Phase 4.** Reconciled 2026-10-07.

- `scripts/capture_orientation_fixtures.py` + `test/fixtures/orientation_manifest.tsv`
  (232 rows) + `test/test_orientation_real_data.py`, wired into
  `make test-realdata`, which refuses to skip. Built on the
  `capture_interval_fixtures.py` pattern this section named, and it reuses the
  capture module via `importlib` rather than reimplementing the digest logic.
- It pins per-region loading under `+`/`-`/`.`, dense pileups, strand
  symmetry, the **SRDF resize and bin coupling** — the four methods this phase
  replaces with `on_resize` — a non-default index, and cross-process
  determinism. (2026-11-20: in fact it covers only `resize_regions(1024)` and
  the `bin_512_valid`-labelled op of that coupling, digested without
  weights, gc or methyl. That gap is why the frozen SRDF reference above
  exists. 2026-12-04: that op's label is historical — `mode="valid"` no
  longer exists; the op is a resize-then-bin composition with no mode
  argument, kept under its old name only so the frozen manifest's keys stay
  stable.)
- Moved earlier than this document specified, deliberately: **Phase 3 moves
  the same four methods SRDF overrides**, so the coupling is disturbed by
  Phase 3 and rewritten by Phase 4. One baseline covers both.

**The baseline found two defects in `from_fragments_h5`'s minus-strand block.
Removing the block deleted both.** That block flipped data at construction.
`fragment_strands` was neither reordered nor swapped: the `[::-1]` was
missing, and `_switch_plus_with_minus_and_minus_with_plus` compared `str`
literals against the `|S1` bytes the h5 returns. `weights` were never reversed
at all. The two defects had one root cause, and the lesson bears on the rest
of this phase. **The block hand-duplicated `reverse_strand()`, and the copy
drifted field by field.** That is CLAUDE.md's first rule, inside the library:
two implementations of one rule drift, and the divergence fails silently. The
fix was to delete the duplicate, not to patch it. 4b's "shared orientation
implementations" exist to keep it deleted.

> **SUPERSEDED, 2026-10-07. Marker added 2026-11-20. Do not act on the claims
> this replaces.** The earlier text of this section said four things:
>
> 1. `from_fragments_h5` reverses coordinates and swaps strands for
>    minus-strand regions.
> 2. The two defects above were **"unfixed pending owner approval"**.
> 3. Consolidating the block onto `reverse_strand()` was owner-gated and "not
>    part of this phase's agreed scope".
> 4. `orientation_manifest.tsv` carried `pinned_broken:<which>` rows, guarded
>    by `test_pinned_broken_rows_exist`, and both defects were `strict=True`
>    xfails.
>
> None of it is true now. Construction-time autoflip was **removed entirely**
> on `main` (`7c8eb55`, 2026-10-07) and released in **v1.5.0**. That deleted
> both defects and the duplicate, so the consolidation in (3) is moot. The
> manifest is 232 of 232 rows `status=correct`, and its allowed-status set is
> `{"correct"}`. The guard is the inverse of the name in (4):
> `test_no_pinned_broken_rows_remain` asserts that none remain. No orientation
> xfails remain. The only strict xfail in this area is the widening test
> under "the hardest problem". This document's own 2026-10-07 reconciliation
> (`308f84d`) already contained the removal and did not update this text.
> In November an implementation agent was briefed from it and told to treat
> the two defects as unfixed constraints.

**Do not regenerate a manifest to make a diff go away.** The `status` column
stays in the comparison keys of both manifests, so a row cannot be quietly
relabelled. Regenerating to clear a diff is exactly how a 592-interval `merge`
regression was once recorded as a deliberate fixture movement in this very
document.

**P1 — `subset_by_region` refuses flipped input. Closed by owner ruling,
2026-11-12** (`fa1a5e3`). `subset_by_region` computed its trims in **genomic**
coordinates off `self.region`. It handed them to `truncate`, which applies
them in the array's **local data-order** frame. The two frames coincide only
while `is_flipped=False`. `reverse_strand` sets `starts_0 = length - stops_0`
and flips the flag, but leaves `self.region` genomic. So on a flipped array,
local index 0 is the genomic right edge, and the trims land on the wrong ends.
The method never read `self.is_flipped`; that was the whole defect. Measured on
real data: region `1100-3011` returned **6 fragments from the wrong side**
where 5 is correct, with a different `dense_array`. It was silent through
every SRDF override.

Ruling: **refuse, do not convert.** `truncate` is correct in its own frame and
is shared by `left_resize`, `right_resize` and `jitter`. The bug was the
caller's assumption about the frame. A trace found no live caller that
legitimately subsets a flipped array. The guard is the first statement of
`subset_by_region`. It **raises `ValueError`; it does not assert**, so
`python -O` cannot strip it. `on_resize` inherits it, so 4a-ii inherits it
too. Both paths refuse the `oriented` dataset in the frozen reference.

> **hg19 through the hook path: ACCEPTED, owner decision 2026-12-04.** Before
> this phase the override path refused every hg19 frame and the hook path
> succeeded. The cause was how the overrides read rows: `iter_region_row`
> built `Region(row.contig, row.start, row.stop)` with no ref, so every region
> took `Region`'s default `ref="hg38"` and `Region.intersect` refused the
> hg19 array. `hg19` is a supported reference (`CONTIG_LENGTHS` has both), so
> that refusal was an accident of the default-ref fallback, not a designed
> guard. It was confirmed to be exactly that, and the owner accepted
> that the hook path's hg19 success is correct. Rather than carry a
> relabelled real-data `hg19` dataset whose only property was to hit that
> accident, it was **retired**: removed from `SRDF_DATASETS` and
> `build_differential_srdfs`, and `test/fixtures/srdf_differential_manifest.tsv`
> dropped exactly its 8 `hg19`/`refused` rows (919 -> 911 rows, verified by
> diff and an independent scratch re-capture; every other row is
> byte-identical). `SRDF_REFUSED_DATASETS` is now `{"oriented"}`. In its
> place, two Ref-phase fixes close the actual gap: `Region.intersect` and
> `iter_region_row` now carry `ref` through (`6ee4f68`), and attaching
> fragment arrays checks the h5's contig lengths against the frame's `ref`
> and raises on a mismatch (`60d4640`) — both needed, because fixing only
> `intersect` left the override path reading rows at the hg38 default and
> so still unable to pass on an hg19 frame. `test_non_hg38_paths_diverge`'s
> eight parametrisations were deleted along with the retired dataset (they
> tested it exclusively); `test_hook_path_matches_frozen_reference` now
> compares every remaining row. `make test-realdata` moved from 69 to 61
> passed — the 8 deleted ids, not a regression.

Where `center_regions_on_tf_motif` *lives* is not decided in this phase — see
"Still open". Its interaction with attached arrays *is* in this phase (owner
decision 2026-12-04): it goes through the same containment check as the other
entry points.

The `joblib` -> `parallel_apply` consolidation stays a later phase, after all
of the above.

## Still open

**Where `center_regions_on_tf_motif` goes.** The largest method on the class
(~150 LOC), it needs JASPAR, a scoring model and a GPU, and defers its torch
and motif imports to call time precisely to keep them off the import path. It
is nominally an annotation source, but it does not fit the
`PositionalAnnotation` shape above: it *relocates* regions rather than
following them, so it is a producer of new geometry, not a responder to it.
Candidates: its own module outside the layer stack, invoked explicitly; or a
"region transform" concept distinct from the annotation protocol. Deferring
the choice is safe — nothing in Phases 0-3 touches it — but Phase 4 should not
try to force it into `on_resize`.

> **Deferring its placement is safe. Its interaction with attached arrays is
> not. Reconciled 2026-11-20.** On an SRDF, the method's re-centring
> (`dataframe.py:684-687`) rewrites `start`, `stop` and `strand`, and no
> override stops it. Attached fragment arrays are left at their old extent
> with no error. `center_on_summit` has the same hazard. See the call-site
> note under "the hardest problem".
>
> **RULED, owner decision 2026-12-04.** 4a-ii routes both `center_on_summit`
> and `center_regions_on_tf_motif` through the layer-2 containment check (see
> the call-site note under "the hardest problem"), so a move that would
> leave attached arrays stale is refused. Separately, `center_on_summit`'s
> strand-blind *registration* is fixed (owner rule D14; see "Orientation"
> under Phase 4). Where the motif method *lives* stays open, as above.

## Not in scope

Name-based source registration and config-driven pipelines.
