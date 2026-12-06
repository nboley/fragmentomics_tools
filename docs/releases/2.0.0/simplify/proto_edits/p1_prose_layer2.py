"""P1: prose pass on the three new layer-2 modules (intervals, geometry,
annotation). Rule: delete history narration (previously / an earlier version /
measured on / phase and finding IDs / dates) and prose that restates the code.
Keep contracts, units, frames of reference and traps. Comment/docstring only:
no executable line changes."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1]) / "fragmentomics_tools"

EDITS = {
"intervals.py": [
("""\"\"\"Interval algebra for region frames.

Five free functions over ``RegionDataFrame`` backed by ``bioframe``.
No ``bioframe`` name, argument or column convention appears in any signature.

Layer 2 of the three-layer model (load → operate → write).  Takes and
returns ``RegionDataFrame``; imports it lazily so that ``import
fragmentomics_tools.intervals`` does not pull in the heavy stack.

See ``docs/architecture/interval_api_design.md`` for the design rationale.
\"\"\"""", """\"\"\"Interval algebra (layer 2) over ``RegionDataFrame``, backed by ``bioframe``.

No ``bioframe`` name, argument or column convention appears in a signature.
See ``docs/architecture/interval_api_design.md``.
\"\"\""""),
("""    \"\"\"Boolean mask, aligned to *idx*: both strands in {"+", "-"} and equal.

    In particular,
    ``"."`` vs ``"."`` and ``None`` vs ``None`` are **not** matches — this
    is the bedtools ``-s`` convention, and the divergence from bioframe's
    equality join that the design document mandates.
    \"\"\"""", """    \"\"\"Boolean mask, aligned to *idx*: both strands in {"+", "-"} and equal.

    ``"."`` vs ``"."`` is NOT a match (bedtools ``-s``; bioframe's equality
    join would say it is).
    \"\"\""""),
("""    \"\"\"Return positionally-indexed copies of the input frames.

    **This is the module's central invariant.** ``bioframe`` reports matches as
    the *labels* of whatever index the input frames carried.  Resetting to
    0..n-1 makes those labels equal to positions, so everything downstream
    is unambiguously positional.

    The returned ``a_pos``/``b_pos`` columns in ``overlap_indices`` and
    ``nearest`` ARE the public contract — callers use
    ``a.iloc[result.a_pos]`` — so the position-space boundary is the whole
    API, not an internal detail mapped back to labels on exit.
    \"\"\"""", """    \"\"\"Positionally-indexed copies of the frames: the module's central invariant.

    ``bioframe`` reports matches as index LABELS; after the reset a label is a
    position. ``a_pos``/``b_pos`` are positions by contract
    (``a.iloc[result.a_pos]``), never labels.
    \"\"\""""),
("""    \"\"\"Sort pair results by ``(a_pos, b_pos)`` and renumber.

    Row order here is **not** incidental. The Phase 0 design made it part of
    the contract deliberately: two implementations can agree on the set of
    pairs and still differ on ordering, which silently breaks any caller that
    zips or positionally indexes the result.

    Without this, the order is **not stable across processes**. Measured on
    964,593 CTCF regions against the hg38 blacklist: three runs of identical
    code on identical input produced three different digests, while pinning
    `PYTHONHASHSEED` made them identical — so something upstream iterates a
    set or dict whose order follows Python's hash randomisation. It is stable
    *within* a process, which is exactly what makes it easy to miss.

    This predates the position-space refactor: the original implementation
    shows the same instability. A library that returns rows in a different
    order on every run cannot be used as a baseline and cannot be reasoned
    about, so it is sorted here rather than documented as a caveat.

    Sorted on positions, which are always plain integers — no mixed-type
    comparison risk.
    \"\"\"""", """    \"\"\"Sort pairs by ``(a_pos, b_pos)`` and renumber. Row order is contract.

    Unsorted, the order follows Python's hash seed: it is stable within a
    process and differs between processes.
    \"\"\""""),
("""    # Validated at entry, not inside the fraction block -- that block is
    # guarded by `min_frac_a > 0 or min_frac_b > 0`, so a check placed there
    # never fires for the one case it exists to catch.
    if pad < 0:""", """    if pad < 0:"""),
("""    # Pad: expand B intervals so a gap < pad still produces an overlap.
    # Half-open overlap: [a_start, a_stop) and [b_start, b_stop) overlap iff
    # b_start < a_stop AND a_start < b_stop.  Expanding B by `pad` on each
    # side makes a gap of G overlap iff G < pad — the `bedtools window -w`
    # convention.
    # Enter position space. Everything below indexes positionally, which is
    # correct BECAUSE of this line -- see _positional.
    a, b = _positional(a, b)
""", """    # Enter position space: everything below indexes positionally.
    a, b = _positional(a, b)

    # Widening B by `pad` per side makes a gap G overlap iff G < pad.
"""),
("""        # bedtools `-r`: the fraction requirement applies reciprocally, i.e.
        # `min_frac_a` must be met against BOTH A and B. Without it the two
        # thresholds are independent. An earlier version made `reciprocal`
        # compute `frac_a_ok & frac_b_ok`, which is identical to the branch
        # below it whenever both thresholds are set and a no-op otherwise --
        # the flag could not change any result.
        if reciprocal:""", """        # bedtools `-r`: `min_frac_a` must hold against BOTH A and B.
        if reciprocal:"""),
("""    \"\"\"Boolean mask: which rows of *a* overlap at least one row in *b*.

    The most-used operation in the family, which is why it has its own name
    rather than being spelled out at each call site.

    Computed **per row**, not per index label. An earlier version was
    `a.index.isin(pairs.a_index)`, which is label membership: when two rows
    share an index label and only one of them overlaps, `isin` marks *both*
    True. `pd.concat` without `ignore_index=True` produces exactly that frame.
    Building the mask positionally makes the result independent of whatever
    index the caller happens to carry.
""", """    \"\"\"Boolean mask: which rows of *a* overlap at least one row in *b*.

    Computed per ROW, not per index label, so duplicate labels (``pd.concat``
    without ``ignore_index``) cannot mark a non-overlapping row.
"""),
("""    # ── bedtools distance convention ──────────────────────────────────
    # bioframe returns the gap (0-based half-open coordinate difference)
    # for non-overlapping pairs, and 0 for both overlapping AND book-ended
    # pairs.  bedtools reports distance = gap + 1 for non-overlapping and
    # 0 for overlapping.  The +1 is not cosmetic: it makes distance == 0
    # unambiguously mean "overlapping", whereas the gap convention conflates
    # overlapping with book-ended.
    #
    # Determine true overlap from coordinates: half-open intervals overlap
    # iff a_start < b_stop AND b_start < a_stop.  Add 1 to every pair that
    # does NOT overlap.  Null b_pos (no neighbour) stays null.
    has_match""", """    # bedtools convention (see docstring): +1 for every pair that does not
    # truly overlap. bioframe gives 0 to book-ended pairs too.
    has_match"""),
("""        truly_overlaps = (a_starts < b_stops) & (b_starts < a_stops)
        # Non-overlapping pairs: distance = gap + 1
        adjustment""", """        truly_overlaps = (a_starts < b_stops) & (b_starts < a_stops)
        adjustment"""),
("""    \"\"\"Reject a negative ``min_dist`` with OUR message, not bioframe's.

    bioframe already rejects it, so this is not a behaviour fix — it is an
    error-surface fix. Without it the caller sees
    ``min_dist>=0 currently required``, which is bioframe's wording: it leaks
    the backend through our API, contradicts the rule that backend arguments
    never appear in our signatures, reads inconsistently beside ``pad``'s
    message, and would change under us if bioframe reworded it.
    \"\"\"""", """    \"\"\"Reject a negative ``min_dist`` in our words, not bioframe's.\"\"\""""),
("""    \"\"\"Assign connected-component labels to rows of *df*.

    Delegates entirely to ``bioframe.cluster(min_dist=...)``.
    ``min_dist=None`` gives strictly-overlapping-only (book-ended stay
    separate); ``min_dist=0`` joins book-ended (the ``bedtools merge -d 0``
    convention).

    **The per-strand split is deliberate and must not be replaced by
    bioframe's ``on=['strand']``.** That parameter is an equality join, so it
    treats ``"."`` as equal to ``"."`` and clusters strandless rows together;
    ``bedtools -s`` treats ``"."`` as *no strand* and never calls two
    strandless features same-stranded. Measured across all nine
    ``(A strand, B strand)`` combinations, those two agree on eight and
    diverge on exactly this one — and strandless is the DEFAULT path in this
    codebase, since ``Region(strand=".")`` normalises to ``None``. Delegating
    here would invert the result on the common case with no error, which is
    why the loop below iterates only ``+`` and ``-`` and leaves every
    unstranded row in a cluster of its own.
    \"\"\"""", """    \"\"\"Connected-component labels for the rows of *df* (``bioframe.cluster``).

    Do NOT replace the per-strand loop with bioframe's ``on=['strand']``: that
    is an equality join, so it clusters strandless ``"."`` rows together,
    while ``bedtools -s`` never calls two strandless features same-stranded.
    Strandless is the default path here, so the swap would silently change
    the common case. Each unstranded row gets a cluster of its own.
    \"\"\""""),
],
"geometry.py": [
("""\"\"\"Geometry operations for region frames.

Free functions for resizing, expanding, truncating, and binning regions.
Layer 2 alongside ``intervals.py``.  Takes and returns frames; does **not**
import ``dataframe.py``.

See ``docs/pending/dataframe_layering_design.md``, Phase 3.
\"\"\"""", """\"\"\"Geometry (layer 2): resize, expand, truncate, centre and bin regions.

Takes and returns frames; never imports ``dataframe.py``. See
``docs/pending/dataframe_layering_design.md``.
\"\"\""""),
("""# ── positional annotations (design: "the hardest problem") ─────────
#
# Every geometry entry point runs one path:
#   snapshot -> compute -> discover -> containment check -> refuse -> hook.
# Nothing here knows what a fragment array is. An annotation column is any
# object-dtype column holding values that satisfy `PositionalAnnotation`.
""", """# ── positional annotations ─────────────────────────────────────────
#
# Every geometry entry point runs one path: discover -> snapshot -> compute
# -> containment check -> refuse -> hook. An annotation column is any
# object-dtype column holding `PositionalAnnotation` values.
"""),
("""    \"\"\"Shared precondition for expand/truncate.

    Called from `expand_regions` and `truncate_regions` before any
    coordinate moves.
    \"\"\"""", """    \"\"\"Refuse a negative expand/truncate amount.\"\"\""""),
("""    \"\"\"Refuse a truncation that would consume a whole region.

    Called from `truncate_regions` before any coordinate moves.
    \"\"\"""", """    \"\"\"Refuse a truncation that would consume a whole region.\"\"\""""),
("""    Regions must already fit: ``L % stride == 0`` and ``L >= window_size``.
    To bin arbitrary regions, centre-trim them first::

        rdf.resize_regions(stride * (rdf.region_lengths // stride))

    That trim is NOT identical to the removed ``mode="valid"``, and the
    difference depends on the parity of BOTH lengths. Writing ``E`` for the
    trimmed length ``stride * (L // stride)``, the trim moves 1 bp against
    the old rule exactly when:

    - strand ``+`` or ``.``: ``L`` is even and ``E`` is odd;
    - strand ``-``: ``L`` is odd and ``E`` is even.

    Whenever ``L`` and ``E`` have the same parity the two rules agree on
    every strand.

    The 1 bp move is on purpose: ``resize_regions`` centres in 5'->3'
    space, so reverse-complement equivalent sites line up. The old rule
    computed its offset as ``(L - E) // 2`` without consulting strand,
    which shifted minus-strand sites 1 bp against plus-strand ones and
    smeared any motif-anchored meta-profile built from both.

    Drop rows with ``L < window_size`` before the trim.
""", """    Regions must already fit: ``L % stride == 0`` and ``L >= window_size``.
    To bin arbitrary regions, drop rows with ``L < window_size``, then
    centre-trim (strand-aware, 5'->3')::

        rdf.resize_regions(stride * (rdf.region_lengths // stride))

    The parity difference from 1.x ``mode="valid"`` is in CHANGELOG.md.
"""),
("""    # We raise rather than truncate or drop the remainder, unlike every
    # other tool we checked: bedtools makewindows, bioframe.binnify and
    # GenomicRanges::slidingWindows truncate the last window;
    # sliding_window_view / torch.unfold drop it; pyranges .tile()
    # overhangs while .window() truncates. None of them errors. Truncation
    # yields variable-width windows, and every consumer here feeds
    # fixed-size model inputs or the fragment-array coupling; the owner
    # confirmed no consumer wants a partial window. Silently dropping a
    # remainder hides where it went, so the caller trims explicitly.
    # bioframe and pyranges expose no stride at all, so the
    # window_size != stride case has no analogue outside bedtools.
    # These are `raise`, not `assert`, so `python -O` cannot strip them.
""", """    # Raise, unlike bedtools/bioframe (truncate) or unfold (drop): every
    # consumer needs fixed-width windows, and a silent remainder hides data.
"""),
],
"annotation.py": [
("""\"\"\"Protocols for annotations stored in object-dtype columns of a region frame.

An annotation is a plain object held per row. Some annotations are
*positional*: their values are indexed by base within the row's region, so
they are meaningless once the region's coordinates move unless they follow.
`RegionFragmentArray` is the current example; a coverage track or a per-base
score would be the next.

`PositionalAnnotation` lets geometry code ask "does this value care when
coordinates move?" with `isinstance(value, PositionalAnnotation)`, without the
annotation inheriting from anything the geometry layer owns. That is why this
is a `runtime_checkable` `Protocol` and not an ABC or a registry: the
annotation's module never imports this one, so the dependency points one way.

This module deliberately imports nothing beyond `typing`. Layer-2 (interval
and geometry) code must be able to import it without pulling in pysam, h5py or
the fragment-array stack.

Layer 2 (``geometry.py``) applies the protocol in every geometry operation:
snapshot -> compute -> discover -> containment check -> refuse -> hook. See
``docs/pending/dataframe_layering_design.md``, section
"`SampleAndRegionDataFrame` — the hardest problem".
\"\"\"""", """\"\"\"Protocols for per-row annotations held in object-dtype columns.

A *positional* annotation is indexed by base within its row's region, so it
must follow when the coordinates move (`RegionFragmentArray` is one).
`PositionalAnnotation` is a `runtime_checkable` `Protocol`, so the
annotation's module never imports this one. This module imports only
`typing`: layer 2 must import it without the fragment-array stack.
\"\"\""""),
],
}
for name, reps in EDITS.items():
    p = root / name
    s = p.read_text()
    for a, b in reps:
        assert s.count(a) == 1, (name, a[:70])
        s = s.replace(a, b)
    p.write_text(s)
print("p1 ok")
