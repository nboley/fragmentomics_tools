"""P2: prose pass on dataframe.py, region.py, fragment_array.py. Same rule as
P1. Comment/docstring only; commented-out code counts as prose here."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1]) / "fragmentomics_tools"

EDITS = {
"dataframe.py": [
("""    def _repr_html_(self, *args, **kwargs):
        # Kept deliberately, unlike the `to_string` override that sat beside it
        # and was deleted with the required-columns assert. That one existed
        # ONLY to dodge the assert, so it became dead weight. This one is
        # measured to produce output identical to the inherited path, so it is
        # defence-in-depth against subclass display quirks rather than a
        # workaround — and removing it would be a display change, not a
        # cleanup. Do not "tidy" the two to match.
        return""", """    def _repr_html_(self, *args, **kwargs):
        # Defence-in-depth against subclass display quirks; output is
        # identical to the inherited path. Removing it is a display change.
        return"""),
("""        overrides, which is the only reason the reconstruction is here.

        This used to read `self[self._required_columns + ...]`, which raised
        `TypeError` on any plain `DataFrameBase` because the base attribute
        was a tuple and the method concatenated a list to it. It had therefore
        never worked on this class.
        \"\"\"""", """        overrides, which is the only reason the reconstruction is here.
        \"\"\""""),
("""        # An empty input yields no records, and `all(...)` is vacuously true on
        # an empty list, which sent this down the concat branch and died in
        # pd.concat([]) with "No objects to concatenate".
        if len(records) == 0:""", """        if len(records) == 0:"""),
("""    Operations between objects with different refs are not allowed, and only
    ``lift_over`` changes the ref (owner rule, 2026-12-04). A plain DataFrame""",
 """    Operations between objects with different refs are not allowed, and only
    ``lift_over`` changes the ref. A plain DataFrame"""),
("""        \"\"\"Check if two region dataframes have identical regions, in the same order.

        This was previously ``__eq__``, which broke the pandas contract
        (element-wise comparison) and made instances unhashable.
        \"\"\"""", """        \"\"\"Check if two region dataframes have identical regions, in the same order.\"\"\""""),
("""        if verify_motif_scores:
            # `self.verify_motif_scores` has never existed -- it is an orphaned
            # reference to the removed `ravel` package (see the commented-out
            # imports at the top of this module), so this branch always raised
            # AttributeError. Every caller in biomarker-projects passes
            # verify_motif_scores=False, which is how a method with 24
            # consumers survived a broken default. The default is now False so
            # the working path is the default one; asking for verification
            # fails loudly and accurately instead of with an AttributeError
            # about a missing attribute.
            raise""", """        if verify_motif_scores:
            raise"""),
("""                If False, report un-liftoverable regions as (None, pd.NA, pd.NA, None).
                Was (None, -1, -1, None); -1 is a legal-looking coordinate that
                silently survives arithmetic, so pd.NA is used instead (I20).
""", """                If False, report un-liftoverable regions as (None, pd.NA, pd.NA, None).
"""),
("""        # Assign POSITIONALLY. The previous version mapped `a_pos` back to
        # `self.index` labels and `join`ed on them, which smears the annotation
        # across every row sharing a label. Measured on a frame from
        # `bin_regions_into_windows` -- 8 windows, index [0,0,0,0,1,1,1,1],
        # exactly one window overlapping -- four rows came back annotated, and
        # three of those do not touch the blacklist at all. A blacklist
        # annotation that errs toward "blacklisted" is the worst direction to
        # be wrong in, so this never goes through labels.
        column""", """        # Assign by POSITION, never by label: binned frames repeat labels, and
        # a label join would mark windows that do not touch the blacklist.
        column"""),
("""            # if "name" in r.columns:
            #    data = dict(name=r["name"])
            # else:
            #    data = None
            data = None
            yield Region(r.contig, r.start, r.stop, strand, ref=self.ref, data=data)""",
 """            yield Region(r.contig, r.start, r.stop, strand, ref=self.ref, data=None)"""),
("""        # `ref=self.ref`: without it the Region defaulted to hg38, and every
        # SRDF fragment-array subset past an hg38 contig end raised on hg19.
        # Strand is still not passed; see the Ref-phase report.
        for _, row""", """        # Strand is NOT passed: every yielded Region is strandless.
        for _, row"""),
("""        \"\"\"Fetch one sequence per region.

        ``fasta_path`` is REQUIRED. It used to default to
        ``self.get_fasta_path()``, which for ``ref='hg38'`` returns a
        hardcoded ``/scratch`` path to a DIFFERENT assembly patch
        (GRCh38.p12) -- so the default either failed on a machine without
        ``/scratch`` or silently answered from another reference.
        \"\"\"""", """        \"\"\"Fetch one sequence per region. ``fasta_path`` is required.\"\"\""""),
("""            # Region.get_sequence returns raw bytes and has no strand
            # handling, and this package has no reverse-complement helper to
            # give it one. Forwarding this flag is what made
            # get_sequence/attach_sequence raise TypeError from the callee --
            # they had never worked. Refuse explicitly rather than ignore.
            if reverse""", """            # Region.get_sequence returns raw bytes with no strand handling.
            if reverse"""),
("""        :param verbose: ignored
        :param return_series: if True the result is returned as a
        :return:
        \"\"\"""", """        :param verbose: ignored
        \"\"\""""),
("""        # refs = set([reg.ref for reg in regions])
        # assert len(refs) == 1
        # ref_from_regions = refs.pop()
        # if ref is None:
        #     ref = ref_from_regions
        # else:
        #     assert ref == ref_from_regions, f"{ref} is not the same as {ref_from_regions}"
        chroms""", """        chroms"""),
("""        \"\"\" \"\"\"
        assert self.index.is_unique""", """        assert self.index.is_unique"""),
("""        # One open handle per (process, path), reused across regions. Passing
        # the path STRING to from_fragments_h5 makes it open and close the h5
        # once PER REGION, which on a real 1.19GB sample cost 96s of a
        # 300-region serial load against 5.6s with the handle reused.
        #
        # An HDF5""", """        # One open handle per (process, path), reused across regions: passing
        # the path string reopens the h5 for every region.
        #
        # An HDF5"""),
],
"region.py": [
("""        # Tuple membership, NOT `in "+-"`. A strandless Region normalises
        # .strand to None, and `None in "+-"` raises TypeError rather than
        # returning False -- which crashed every strandless comparison,
        # including intersects(), cmp(), is_subregion() and __lt__.
        if self.strand""", """        # Tuple membership, NOT `in "+-"`: strand may be None.
        if self.strand"""),
("""        # `strand`, not `self.strand` -- the branching above exists precisely
        # to decide which operand's strand survives, and passing self.strand
        # discarded that answer. Only reachable case that differs is
        # strandless.intersect(stranded), which raised TypeError before the
        # `in ("+", "-")` fix, so no previously-working result changes.
        # `ref=self.ref`: the two refs are equal (checked above). Omitting it
        # defaulted the result to hg38, so an hg19 region past the hg38
        # contig end raised here -- and through intersects()/is_subregion().
        return""", """        # `ref=self.ref`: omitted, it defaults to hg38 and an hg19 region past
        # the hg38 contig end raises.
        return"""),
("""        # Region(100, 200, '+').five_prime_shift(-50) == Region(50, 200, '+')
        # Region(100, 200, '-').five_prime_shift(-50) == Region(100, 250, '-')
        # TODO -- add some doc tests
        \"\"\"""", """        # Region(100, 200, '+').five_prime_shift(-50) == Region(50, 200, '+')
        # Region(100, 200, '-').five_prime_shift(-50) == Region(100, 250, '-')
        \"\"\""""),
("""        # Region(100, 200, '+').three_prime_shift(-50) == Region(100, 150, '+')
        # Region(100, 200, '-').three_prime_shift(-50) == Region(50, 200, '-')
        # TODO -- add some doc tests
        \"\"\"""", """        # Region(100, 200, '+').three_prime_shift(-50) == Region(100, 150, '+')
        # Region(100, 200, '-').three_prime_shift(-50) == Region(50, 200, '-')
        \"\"\""""),
],
"fragment_array/fragment_array.py": [
("""    ``CONTIG_LENGTHS[ref]``, for each of ``contigs``. Attaching an hg38 h5
    under ``ref="hg19"`` otherwise succeeds and silently labels hg38
    fragments as hg19 (owner rule, 2026-12-04: operations between different
    refs are not allowed). A contig absent from either side is not compared.""",
 """    ``CONTIG_LENGTHS[ref]``, for each of ``contigs``. Attaching an hg38 h5
    under ``ref="hg19"`` otherwise succeeds and silently labels hg38
    fragments as hg19. A contig absent from either side is not compared."""),
("""        # NOTE: __radd__ is only called when __add__ is not defined on both left/right.
        #  so typically this will be if the user is doing something weird. It also happens
        #  when you call sum([a b c]) by default which adds 0 as the base case. 0 is an ok
        #  additive identity though so hack things so that sum does what we want.
        #  Worst case this misses a user error where the user says 0+fragment_array, but the
        #  behavior here is arguably what you would want in that case.
        if other""", """        # 0 is the additive identity, so sum([a, b, c]) works.
        if other"""),
("""        sampler is ``np.random.default_rng``, and NumPy does not guarantee
        ``Generator`` streams across releases (only the legacy ``RandomState``
        is frozen), so pinning the exact fragments kept would break on the
        next numpy upgrade -- as it already did once.""", """        sampler is ``np.random.default_rng``, and NumPy does not guarantee
        ``Generator`` streams across releases (only the legacy ``RandomState``
        is frozen)."""),
("""        # The trims below are computed in GENOMIC coordinates but `truncate`
        # applies them in the array's LOCAL data order; the two coincide only
        # while unflipped. Owner ruling (Phase 4a-i): refuse, do not convert.
        # A raise, not an assert, so `python -O` cannot strip it.
        if self.is_flipped:""", """        # The trims below are computed in GENOMIC coordinates but `truncate`
        # applies them in the array's LOCAL data order; the two coincide only
        # while unflipped. Refuse, do not convert. Every check here is a
        # raise, not an assert, so `python -O` cannot strip it.
        if self.is_flipped:"""),
("""        # Refuse a subregion that widens past either edge; never clamp.
        # A raise, not an assert, so `python -O` cannot strip it.
        left_amt""", """        # Refuse a subregion that widens past either edge; never clamp.
        left_amt"""),
("""                    # np.chararray was removed in numpy 2.0. Its default dtype
                    # was 'S1', so this is the exact equivalent — verified to
                    # produce a byte-identical .tobytes() for load() to decode.
                    data""", """                    # 'S1' bytes: load() decodes them with .tobytes().
                    data"""),
("""        This used to auto-flip on a minus-strand region, and two defects lived
        in that block — `fragment_strands` was neither reordered nor actually
        swapped, and `weights` was never reversed at all. The block
        hand-duplicated `reverse_strand()` and the copy had drifted field by
        field. Removing it deleted both defects rather than patching them.

""", ""),
],
}
for name, reps in EDITS.items():
    p = root / name
    s = p.read_text()
    for a, b in reps:
        assert s.count(a) == 1, (name, a[:70])
        s = s.replace(a, b)
    p.write_text(s)
print("p2 ok")
