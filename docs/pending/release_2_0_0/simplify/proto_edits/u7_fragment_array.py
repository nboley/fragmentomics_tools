"""U7 (fragment_array.py): one per-fragment concatenation for FA.__add__,
RFA.__add__ and merge_fragment_arrays; one field comparison for both __eq__;
one __str__; table-driven _default_fields and supp_data unpacking.
fragment_strands keeps its two separate rules (they differ on None/empty)."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/fragment_array/fragment_array.py"
s = p.read_text()
reps = [
# helper, placed after _fragment_strands_are_equal
("""def _fragment_strands_are_equal(fs1, fs2):
    if (fs1 is None or len(fs1) == 0) and (fs2 is None or len(fs2) == 0):
        return True
    return numpy.all(fs1 == fs2)
""", """def _fragment_strands_are_equal(fs1, fs2):
    if (fs1 is None or len(fs1) == 0) and (fs2 is None or len(fs2) == 0):
        return True
    return numpy.all(fs1 == fs2)


_METHYL_FIELDS = ("num_cpgs", "num_converted_cpgs", "num_cytosines", "num_converted_cytosines")
_PER_FRAGMENT_FIELDS = ("starts_0", "stops_0", "weights") + _METHYL_FIELDS


def _concat_per_fragment(ars):
    \"\"\"Concatenate every per-fragment array of ``ars`` except fragment_strands.

    ``gc`` is kept only when EVERY input has it; a partial gc array would be
    misaligned with the fragments.
    \"\"\"
    fields = {k: numpy.concatenate([getattr(a, k) for a in ars]) for k in _PER_FRAGMENT_FIELDS}
    fields["gc"] = (numpy.concatenate([a.gc for a in ars])
                    if all(a.gc is not None for a in ars) else None)
    return fields
"""),
# _default_fields
("""        self._default_fields = set()
        if weights is None:
            self._default_fields.add('weights')
        if num_cpgs is None:
            self._default_fields.add('num_cpgs')
        if num_converted_cpgs is None:
            self._default_fields.add('num_converted_cpgs')
        if num_cytosines is None:
            self._default_fields.add('num_cytosines')
        if num_converted_cytosines is None:
            self._default_fields.add('num_converted_cytosines')
""", """        optional = dict(weights=weights, num_cpgs=num_cpgs, num_converted_cpgs=num_converted_cpgs,
                        num_cytosines=num_cytosines, num_converted_cytosines=num_converted_cytosines)
        self._default_fields = {k for k, v in optional.items() if v is None}
"""),
# FA.__add__
("""        starts_0 = numpy.concatenate([self.starts_0, other.starts_0])
        stops_0 = numpy.concatenate([self.stops_0, other.stops_0])
        weights = numpy.concatenate([self.weights, other.weights])
        fragment_strands = _concat_fragment_strands(
            self.fragment_strands, other.fragment_strands
        )
        num_cpgs = numpy.concatenate([self.num_cpgs, other.num_cpgs])
        num_converted_cpgs = numpy.concatenate([self.num_converted_cpgs, other.num_converted_cpgs])
        num_cytosines = numpy.concatenate([self.num_cytosines, other.num_cytosines])
        num_converted_cytosines = numpy.concatenate([self.num_converted_cytosines, other.num_converted_cytosines])

        # gc handling: concatenate if both have gc, else None. Mixed gc/None produces
        # None rather than a misaligned array — gc becomes "unavailable" for the merged
        # result, which is semantically correct (we can't provide gc for all fragments).
        if self.gc is not None and other.gc is not None:
            gc = numpy.concatenate([self.gc, other.gc])
        else:
            gc = None

        assert (
            self.max_frag_len == other.max_frag_len
        ), "Max fragment length mismatch: {self.max_frag_len} != {other.max_frag_len}"
        # Data has presumably been validated already for left/right, so skip the check for performance.
        return self._replace(
            starts_0=starts_0,
            stops_0=stops_0,
            weights=weights,
            fragment_strands=fragment_strands,
            num_cpgs=num_cpgs,
            num_converted_cpgs=num_converted_cpgs,
            num_cytosines=num_cytosines,
            num_converted_cytosines=num_converted_cytosines,
            gc=gc,
            validate_data=False,
        )
""", """        fragment_strands = _concat_fragment_strands(
            self.fragment_strands, other.fragment_strands
        )
        assert (
            self.max_frag_len == other.max_frag_len
        ), "Max fragment length mismatch: {self.max_frag_len} != {other.max_frag_len}"
        # Data has presumably been validated already for left/right, so skip the check for performance.
        return self._replace(
            **_concat_per_fragment([self, other]),
            fragment_strands=fragment_strands,
            validate_data=False,
        )
"""),
# FA.__eq__ body -> helper
("""        if (
            self.length != other.length
            or self.max_frag_len != other.max_frag_len
            or self.n_frags != other.n_frags
        ):
            return False
        self.sort_in_place()
        other.sort_in_place()

        return (
            numpy.all(self.starts_0 == other.starts_0)
            and numpy.all(self.stops_0 == other.stops_0)
            and numpy.allclose(self.weights, other.weights)
            and _fragment_strands_are_equal(
                self.fragment_strands, other.fragment_strands
            )
            and numpy.all(self.num_cpgs == other.num_cpgs)
            and numpy.all(self.num_converted_cpgs == other.num_converted_cpgs)
            and numpy.all(self.num_cytosines == other.num_cytosines)
            and numpy.all(self.num_converted_cytosines == other.num_converted_cytosines)
        )
""", """        if (
            self.length != other.length
            or self.max_frag_len != other.max_frag_len
            or self.n_frags != other.n_frags
        ):
            return False
        return self._same_fragments(other)

    def _same_fragments(self, other):
        # sort_in_place RETURNS a sorted copy, so these two calls leave the
        # comparison order-sensitive. Kept as-is: see PLAN "found defects".
        self.sort_in_place()
        other.sort_in_place()
        return (
            numpy.all(self.starts_0 == other.starts_0)
            and numpy.all(self.stops_0 == other.stops_0)
            and numpy.allclose(self.weights, other.weights)
            and _fragment_strands_are_equal(
                self.fragment_strands, other.fragment_strands
            )
            and numpy.all([numpy.all(getattr(self, k) == getattr(other, k)) for k in _METHYL_FIELDS])
        )
"""),
# RFA.__eq__ body
("""        if (
            self.region != other.region
            or self.max_frag_len != other.max_frag_len
            or self.n_frags != other.n_frags
        ):
            return False
        self.sort_in_place()
        other.sort_in_place()
        return (
            numpy.all(self.starts_0 == other.starts_0)
            and numpy.all(self.stops_0 == other.stops_0)
            and numpy.allclose(self.weights, other.weights)
            and _fragment_strands_are_equal(
                self.fragment_strands, other.fragment_strands
            )
            and numpy.all(self.num_cpgs == other.num_cpgs)
            and numpy.all(self.num_converted_cpgs == other.num_converted_cpgs)
            and numpy.all(self.num_cytosines == other.num_cytosines)
            and numpy.all(self.num_converted_cytosines == other.num_converted_cytosines)
        )
""", """        if (
            self.region != other.region
            or self.max_frag_len != other.max_frag_len
            or self.n_frags != other.n_frags
        ):
            return False
        return self._same_fragments(other)
"""),
# __str__: one body, a per-class prefix
("""    def __str__(self):
        return (
            f"FragmentArray(n_frags={self.n_frags}, "
            f"length={self.length}, \"""", """    def _str_prefix(self):
        return f"FragmentArray(n_frags={self.n_frags}, "

    def __str__(self):
        return (
            self._str_prefix() +
            f"length={self.length}, \""""),
("""    def __str__(self):
        return (
            f"RegionFragmentArray(n_frags={self.n_frags}, "
            f"region={self.region}, "
            f"length={self.length}, "
            f"starts_0={self.frag_str(self.starts_0)}, "
            f"stops_0={self.frag_str(self.stops_0)}, "
            f"strand={self.frag_str(self.fragment_strands) if self.fragment_strands is not None else None}, "
            f"weights={self.frag_str(self.weights)}, "
            f"num_cpgs={self.frag_str(self.num_cpgs)}, "
            f"num_converted_cpgs={self.frag_str(self.num_converted_cpgs)}, "
            f"num_cytosines={self.frag_str(self.num_cytosines)}, "
            f"num_converted_cytosines={self.frag_str(self.num_converted_cytosines)}, "
            f"max_frag_len={self.max_frag_len})"
        )
""", """    def _str_prefix(self):
        return f"RegionFragmentArray(n_frags={self.n_frags}, region={self.region}, "
"""),
# RFA.__add__
("""        starts_0 = numpy.concatenate([self.starts_0, other.starts_0])
        stops_0 = numpy.concatenate([self.stops_0, other.stops_0])
        max_frag_len = min(self.max_frag_len, other.max_frag_len)
        weights = numpy.concatenate([self.weights, other.weights])

        fragment_strands = _concat_fragment_strands(
            self.fragment_strands, other.fragment_strands
        )

        num_cpgs = numpy.concatenate([self.num_cpgs, other.num_cpgs])
        num_converted_cpgs = numpy.concatenate([self.num_converted_cpgs, other.num_converted_cpgs])
        num_cytosines = numpy.concatenate([self.num_cytosines, other.num_cytosines])
        num_converted_cytosines = numpy.concatenate([self.num_converted_cytosines, other.num_converted_cytosines])

        # gc handling: concatenate if both have gc, else None. Mixed gc/None produces
        # None rather than a misaligned array — gc becomes "unavailable" for the merged
        # result, which is semantically correct (we can't provide gc for all fragments).
        if self.gc is not None and other.gc is not None:
            gc = numpy.concatenate([self.gc, other.gc])
        else:
            gc = None

        if region is None:
            return FragmentArray(
                starts_0=starts_0,
                stops_0=stops_0,
                length=self.length,
                weights=weights,
                fragment_strands=fragment_strands,
                num_cpgs=num_cpgs,
                num_converted_cpgs=num_converted_cpgs,
                num_cytosines=num_cytosines,
                num_converted_cytosines=num_converted_cytosines,
                max_frag_len=max_frag_len,
                gc=gc,
                validate_data=False,
            )
        return RegionFragmentArray(
            starts_0=starts_0,
            stops_0=stops_0,
            max_frag_len=self.max_frag_len,
            weights=weights,
            fragment_strands=fragment_strands,
            num_cpgs=num_cpgs,
            num_converted_cpgs=num_converted_cpgs,
            num_cytosines=num_cytosines,
            num_converted_cytosines=num_converted_cytosines,
            region=region,
            gc=gc,
            validate_data=False,
        )
""", """        fields = _concat_per_fragment([self, other])
        fields["fragment_strands"] = _concat_fragment_strands(
            self.fragment_strands, other.fragment_strands
        )
        if region is None:
            return FragmentArray(
                length=self.length,
                max_frag_len=min(self.max_frag_len, other.max_frag_len),
                validate_data=False,
                **fields,
            )
        return RegionFragmentArray(
            region=region, max_frag_len=self.max_frag_len, validate_data=False, **fields
        )
"""),
# from_fragments_h5 supp_data unpacking
("""        if generate_weights_callback is not None:
            weights = generate_weights_callback(starts, stops, supp_data)
        else:
            weights = None

        if return_methyl:
            num_cpgs = supp_data["num_cpgs"]
            num_converted_cpgs = supp_data["num_converted_cpgs"]
            num_cytosines = supp_data["num_cytosines"]
            num_converted_cytosines = supp_data["num_converted_cytosines"]
        else:
            num_cpgs, num_converted_cpgs, num_cytosines, num_converted_cytosines = None, None, None, None

        if include_fragment_strand:
            fragment_strands = supp_data["strand"]
        else:
            fragment_strands = None

        if return_gc:
            gc = supp_data['gc']
        else:
            gc = None
""", """        weights = (generate_weights_callback(starts, stops, supp_data)
                   if generate_weights_callback is not None else None)
        methyl = {k: supp_data[k] for k in _METHYL_FIELDS} if return_methyl else {}
        fragment_strands = supp_data["strand"] if include_fragment_strand else None
        gc = supp_data["gc"] if return_gc else None
"""),
("""            validate_data=True,
            fragment_strands=fragment_strands,
            num_cpgs=num_cpgs,
            num_converted_cpgs=num_converted_cpgs,
            num_cytosines=num_cytosines,
            num_converted_cytosines=num_converted_cytosines,
            weights=weights,
            is_flipped=False,
            gc=gc,
        )

        return rfa
""", """            validate_data=True,
            fragment_strands=fragment_strands,
            weights=weights,
            is_flipped=False,
            gc=gc,
            **methyl,
        )

        return rfa
"""),
# merge_fragment_arrays
("""    starts = numpy.concatenate([ar.starts_0 for ar in ars])
    stops = numpy.concatenate([ar.stops_0 for ar in ars])

    if all(ar.fragment_strands is None for ar in ars):""", """    if all(ar.fragment_strands is None for ar in ars):"""),
("""    weights = numpy.concatenate([ar.weights for ar in ars])
    num_cpgs = numpy.concatenate([ar.num_cpgs for ar in ars])
    num_converted_cpgs = numpy.concatenate([ar.num_converted_cpgs for ar in ars])
    num_cytosines = numpy.concatenate([ar.num_cytosines for ar in ars])
    num_converted_cytosines = numpy.concatenate([ar.num_converted_cytosines for ar in ars])

    # Same rule as the pairwise __add__ paths: concatenate only when EVERY
    # input has gc, else None. A partial array would be misaligned, which is
    # the one outcome that must not happen.
    #
    # No flip handling is needed here. When make_data_direction_match_strand
    # applies, `ars` was already rebound above to the flipped members, and
    # reverse_strand reverses gc with the rest -- so these are the post-flip
    # arrays and their gc is already in the right order. That correctness
    # depends on flipping BEFORE this concatenation; test_merge_gc_flipped
    # pins it.
    if all(ar.gc is not None for ar in ars):
        gc = numpy.concatenate([ar.gc for ar in ars])
    else:
        gc = None

    if len(regions) == 1 and regions[0] is not None and not force_fragment_array:
        region = regions.pop()
        return RegionFragmentArray(
            starts,
            stops,
            fragment_strands=fragment_strands,
            weights=weights,
            max_frag_len=ars[0].max_frag_len,
            region=region,
            num_cpgs=num_cpgs,
            num_converted_cpgs=num_converted_cpgs,
            num_cytosines=num_cytosines,
            num_converted_cytosines=num_converted_cytosines,
            gc=gc,
        )
    else:
        return FragmentArray(
            starts,
            stops,
            fragment_strands=fragment_strands,
            weights=weights,
            max_frag_len=ars[0].max_frag_len,
            length=ars[0].length,
            num_cpgs=num_cpgs,
            num_converted_cpgs=num_converted_cpgs,
            num_cytosines=num_cytosines,
            num_converted_cytosines=num_converted_cytosines,
            gc=gc,
        )
""", """    # `ars` already holds the flipped members, and reverse_strand reverses
    # gc with everything else, so concatenating AFTER the flip keeps every
    # field aligned (test_merge_gc_flipped).
    fields = _concat_per_fragment(ars)
    if len(regions) == 1 and regions[0] is not None and not force_fragment_array:
        return RegionFragmentArray(
            fragment_strands=fragment_strands, max_frag_len=ars[0].max_frag_len,
            region=regions.pop(), **fields,
        )
    return FragmentArray(
        fragment_strands=fragment_strands, max_frag_len=ars[0].max_frag_len,
        length=ars[0].length, **fields,
    )
"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
p.write_text(s)
print("u7 ok")
