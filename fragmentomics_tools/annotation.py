"""Protocols for annotations stored in object-dtype columns of a region frame.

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

See ``docs/pending/dataframe_layering_design.md``, section
"`SampleAndRegionDataFrame` — the hardest problem", for the four rules that
govern how layer 2 applies the protocol. Nothing applies it yet: the SRDF
geometry overrides in ``dataframe.py`` are still the code that runs.
"""

from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

if TYPE_CHECKING:
    from fragmentomics_tools.region import Region


@runtime_checkable
class PositionalAnnotation(Protocol):
    """A per-row annotation that must follow its row's region when it moves.

    `shrink_only` is a class attribute, not a method, so a caller can decide
    whether a transform is permissible before touching any row. True means
    the annotation can only narrow onto a sub-region of its current one --
    widening would need data it does not hold.

    `isinstance` checks only that both members exist. It cannot check that
    `shrink_only` is a bool or that `on_resize` has the right signature.
    Because the protocol has a non-method member, `issubclass` raises
    `TypeError`; test instances, not classes.
    """

    shrink_only: ClassVar[bool]

    def on_resize(self, region: "Region") -> "PositionalAnnotation":
        """Return this annotation transformed onto `region`.

        `region` is the NEW region for this row. Must not mutate self. May
        return `self` when nothing changes (e.g. `region` equals the current
        one); callers must not rely on getting a distinct object.
        """
        ...
