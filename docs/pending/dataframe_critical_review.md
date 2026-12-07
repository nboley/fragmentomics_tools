# `dataframe.py` — load-bearing invariants and open findings

**Scope:** `fragmentomics_tools/dataframe.py` and its subclasses
(`DataFrameBase` -> `RegionDataFrame` -> `SampleAndRegionDataFrame`, and
`SampleDataFrame`).

This file holds two things: invariants that are true and easy to break again,
and findings that are still open. It deliberately carries **no status**
— no test counts, no "last reconciled" date, no closed-findings ledger.
Status inside a design document goes stale by construction: this file was
reconciled twice and went stale both times, the second time reporting four
fixed findings as open. A reader who trusts a stale ledger re-investigates
closed work.

Current test counts live in `CLAUDE.md`, which also warns that they move with
almost every commit. The history of the original 57 findings is in git.

---

## Invariants

CLAUDE.md carries the repo-wide traps. These are specific to this module and
each one has already cost something.

**Class-level defaults are tuples on the base and lists on subclasses, and
that asymmetry is deliberate.** `DataFrameBase` uses `_metadata = ()` so a
mutable default cannot be shared; subclasses use `_metadata = ["ref"]` because
pandas concatenates these during propagation and `tuple + list` raises
`TypeError`. A review once called the inconsistency cosmetic and recommended
unifying it; applying that broke 69 library and 25 `background_model` tests.

**Overlap joins return whole-A intervals, not geometric intersections.**
`intervals.overlap_indices` reports which A rows overlap which B rows — it is
bedtools `-wa -wb`, not a clip. Nothing in the library returns the geometric
intersection, and the overlap *length* (`overlap_bases`) is provided instead
because no caller has needed the clipped coordinates.

**The pre-binning trim is centred, not start-anchored.**
`bin_regions_into_windows` no longer has a `mode=`; regions must already be a
stride multiple, and callers trim with
`resize_regions(stride * (region_lengths // stride))`. That trim must
split the leftover remainder as evenly as possible between the two ends
(an odd remainder puts the extra base per D14), in 5'->3' space so
minus-strand sites mirror plus-strand ones (owner ruling D14, 2026-12-02). Callers centre regions on a feature
(`center_on_summit().resize_regions(...)`) and then bin; start-anchoring drops
the whole remainder off the right and silently decentres every meta-profile.
This broke once and was caught only because a guard test pins exact
coordinates — window *counts* are identical under both anchorings, so any
count-based or bounds-based assertion passes either way.

**`parallel_apply` must be called from the main thread** and raises if not. It
also must not leave a `tqdm` monitor thread behind. tqdm stores its monitor on
the class that built the bar, so `tqdm.auto` and `tqdm.notebook` keep their
own; checking only `tqdm.std.tqdm.monitor` misses the notebook case, which is
where essentially every caller runs.

---

## Open

**`parallel_apply` residual fork exposure.** The guard stops *us* forking from
a non-main thread. It cannot stop a lock being held by a thread we did not
start, so a caller running its own `ProcessPoolExecutor` concurrently can
still deadlock a worker. Demonstrated, not theoretical. Closing it means
abandoning `fork`, and with it lambda support and copy-on-write frames.
Recorded in the `parallel_apply` docstring.

**Cross-ref combination has two known holes.** The owner rule is that
operations between objects with different refs are not allowed. The check is
`RegionDataFrame.__finalize__` on `method="concat"`, so it fires only where
pandas builds the result through concat: `pd.concat`, `merge`, `join` and
`pd.merge` raise on pandas 2.3, as do `RegionDataFrame.concat` and `&`.
Three cases escape it. `combine_first` on two frames with different refs
silently takes the LEFT frame's ref. `update` copies an hg19 frame's
coordinates into an hg38 frame in place, with no error. A `pd.concat` whose
FIRST object is a plain DataFrame builds a plain DataFrame and never reaches
the check. The first and last are recorded in the `RegionDataFrame` class
docstring; `update` is not. Other pandas combinators have not been checked.

---

## Not in this file

**Fragment orientation.** `from_fragments_h5` no longer orients anything: it
always returns genomic order with `is_flipped=False`, whatever the region's
strand, and orientation is the consumer's job via `reverse_strand()` or
`make_data_direction_match_strand()`. Subset first and orient afterwards —
`subset_by_region` refuses a flipped array. Per-field alignment (`gc` and the
other per-fragment arrays) through flips and merges is guarded by
`test/fragment_array/test_gc_alignment.py`. All of this belongs to
`fragment_array/`, not here, and CLAUDE.md carries the traps. It matters for
the annotation protocol work — see the handoff.

**Previously tracked findings S3-S9.** S3, S4 and S5 are fixed in the code.
S6-S9 were low severity, were never re-verified, and named a `SampleDataFrame`
that has since shrunk to three methods, so they cannot be carried forward as
findings. If any of them still matters it needs re-finding against the current
class, not reviving from this list.
