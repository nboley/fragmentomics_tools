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

Layer 2 (``geometry.py``) applies the protocol in every geometry operation:
discover -> snapshot -> compute -> containment check -> refuse -> hook. See
``docs/architecture/dataframe_layering_design.md``, section
"`SampleAndRegionDataFrame` — the hardest problem".
"""

from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

if TYPE_CHECKING:
    from fragmentomics_tools.region import Region

__all__ = ["PositionalAnnotation", "AnnotationCannotFollowError"]


@runtime_checkable
class PositionalAnnotation(Protocol):
    """A per-row annotation that must follow its row's region when it moves.

    `can_widen` is a class attribute, not a method, so layer 2 can decide
    whether a transform is permissible before touching any row. False (the
    default for anything that can only narrow) means an output row may not
    reach outside its parent row's span -- widening would need data the
    annotation does not hold.

    `isinstance` checks only that both members exist. It cannot check that
    `can_widen` is a bool or that `on_resize` has the right signature.
    Because the protocol has a non-method member, `issubclass` raises
    `TypeError`; test instances, not classes.

    Do not subclass `str`, `bytes`, a number or a date/time type: geometry
    skips columns whose values all infer as one scalar kind, so such an
    annotation would not be found.
    """

    can_widen: ClassVar[bool] = False

    def on_resize(self, region: "Region") -> "PositionalAnnotation":
        """Return this annotation transformed onto `region`.

        `region` is the NEW region for this row, built with its strand and
        ref. Must not mutate self. May return `self` when nothing changes
        (e.g. `region` equals the current one); callers must not rely on
        getting a distinct object.
        """
        ...


class AnnotationCannotFollowError(ValueError):
    """A geometry operation would move a row where its annotation cannot go.

    Raised before any row is transformed. A `ValueError` subclass so callers
    that already catch `ValueError` from geometry operations keep working.
    """

    def __init__(self, column, method, detail):
        self.column = column
        self.method = method
        self.detail = detail
        super().__init__(
            f"{method}: column {column!r} holds positional annotations that "
            f"cannot follow this transform; {detail}. Detach the annotation "
            f"(drop the {column!r} column), transform, then re-attach it."
        )

    def __reduce__(self):
        # Pickle rebuilds from the constructor arguments. The default calls
        # cls(message), which raises TypeError, so a refusal raised in a
        # worker became BrokenProcessPool (or a hang in multiprocessing.Pool).
        # The state dict carries anything else set on the instance, such as
        # notes added with add_note().
        return (type(self), (self.column, self.method, self.detail), self.__dict__)
