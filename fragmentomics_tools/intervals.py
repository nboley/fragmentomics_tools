"""Interval algebra for region frames.

Five free functions over ``RegionDataFrame`` backed by ``bioframe``, also
available as methods of the ``df.intervals`` accessor on any DataFrame.
No ``bioframe`` name, argument or column convention appears in any signature.

Layer 2 of the three-layer model (load → operate → write).  Takes and
returns ``RegionDataFrame``; imports it lazily so that ``import
fragmentomics_tools.intervals`` does not pull in the heavy stack.

Every argument may also be a plain ``pandas.DataFrame`` with the same
columns. It carries no ref, so it never fails the same-ref check.

See ``docs/architecture/interval_api_design.md`` for the design rationale.
"""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from fragmentomics_tools.dataframe import RegionDataFrame

# Column convention used by every RegionDataFrame in this codebase.
_COLS = ("contig", "start", "stop")

_VALID_HOW = frozenset({"inner", "left", "right", "outer", "anti"})


def _ref(frame):
    """The frame's ref, or None for a plain DataFrame (which carries none).

    Same test as ``dataframe._raise_if_mixed_refs``: only ``ref`` in
    ``_metadata`` counts, so a plain frame with a ``ref`` COLUMN has no ref.
    """
    if "ref" not in getattr(frame, "_metadata", ()):
        return None
    return getattr(frame, "ref", None)


def _assert_same_ref(a: "RegionDataFrame", b: "RegionDataFrame") -> None:
    """Raise on two different refs. A plain DataFrame carries no ref and never
    conflicts (ref rule; CHANGELOG B19), so it is accepted on either side."""
    ref_a, ref_b = _ref(a), _ref(b)
    if ref_a is not None and ref_b is not None and ref_a != ref_b:
        raise ValueError(
            f"RegionDataFrames must have the same reference: "
            f"{ref_a!r} vs {ref_b!r}"
        )


def _strand_values(df) -> np.ndarray:
    """Each row's strand, as an object array: the one strand rule for every op.

    Every value is ``"+"``, ``"-"`` or ``"."``. A frame without a ``strand``
    column is strandless, so every row is ``"."``; so is any value other
    than ``"+"``/``"-"``, including ``None``, ``NaN`` and ``pd.NA``. Under
    ``same_strand`` a ``"."`` row matches nothing (bedtools ``-s``).
    """
    if "strand" not in df.columns:
        return np.full(len(df), ".", dtype=object)
    s = df["strand"]
    return np.where(s.isin(["+", "-"]).to_numpy(), s.to_numpy(dtype=object), ".")


def _strand_mask(a, b, idx, same_strand: bool) -> pd.Series:
    """Return a boolean mask selecting rows that satisfy the strand constraint.

    When *same_strand* is False every row passes.  When True, rows match
    only when both strands are in {"+", "-"} and are equal.  In particular,
    ``"."`` vs ``"."`` and ``None`` vs ``None`` are **not** matches — this
    is the bedtools ``-s`` convention, and the divergence from bioframe's
    equality join that the design document mandates.
    """
    if not same_strand:
        return pd.Series(True, index=idx.index)

    # Positional: callers pass frames already normalised by `_positional`.
    a_strand = _strand_values(a)[idx["a_pos"].values.astype(int)]
    b_strand = _strand_values(b)[idx["b_pos"].values.astype(int)]

    stranded_a = (a_strand == "+") | (a_strand == "-")
    stranded_b = (b_strand == "+") | (b_strand == "-")
    return pd.Series(
        stranded_a & stranded_b & (a_strand == b_strand),
        index=idx.index,
    )


def _positional(*frames):
    """Return positionally-indexed copies of the input frames.

    **This is the module's central invariant.** ``bioframe`` reports matches as
    the *labels* of whatever index the input frames carried.  Resetting to
    0..n-1 makes those labels equal to positions, so everything downstream
    is unambiguously positional.

    The returned ``a_pos``/``b_pos`` columns in ``overlap_indices`` and
    ``nearest`` ARE the public contract — callers use
    ``a.iloc[result.a_pos]`` — so the position-space boundary is the whole
    API, not an internal detail mapped back to labels on exit.
    """
    return tuple(f.reset_index(drop=True) for f in frames)


def _unmatched_pairs(a_pos, b_pos, extra_col, extra_fill):
    """Pair rows with no partner: the one builder of unmatched rows.

    Used for rows that no pair survived, and for an empty input. An empty
    frame is an ordinary input -- the result of a filter -- but ``bioframe``
    cannot take one: a zero-row slice fails inside
    ``closest``/``overlap(how="left")``, and ``from_bed`` on an empty file
    gives object-dtype columns that bioframe rejects as an invalid bedFrame.
    *a_pos* rows get a null partner, then *b_pos* rows get a null partner.
    *a_pos* rows carry *extra_fill* in *extra_col*; *b_pos* rows carry
    ``pd.NA``, as unmatched B rows do on the non-empty path.
    """
    n_a, n_b = len(a_pos), len(b_pos)
    return pd.DataFrame({
        "a_pos": pd.array(list(a_pos) + [pd.NA] * n_b, dtype="Int64"),
        "b_pos": pd.array([pd.NA] * n_a + list(b_pos), dtype="Int64"),
        extra_col: pd.array([extra_fill] * n_a + [pd.NA] * n_b, dtype="Int64"),
    })


def _deterministic_order(idx):
    """Sort pair results by ``(a_pos, b_pos)`` and renumber.

    Row order is part of the contract: two implementations can agree on the
    set of pairs and still differ on ordering, which silently breaks any
    caller that zips or positionally indexes the result.

    Without this, the order is **not stable across processes**. Measured on
    964,593 CTCF regions against the hg38 blacklist: three runs of identical
    code on identical input produced three different digests, while pinning
    `PYTHONHASHSEED` made them identical — so something upstream iterates a
    set or dict whose order follows Python's hash randomisation. It is stable
    *within* a process, which is exactly what makes it easy to miss.

    A library that returns rows in a different order on every run cannot be
    used as a baseline and cannot be reasoned about, so it is sorted here
    rather than documented as a caveat.

    Sorted on positions, which are always plain integers — no mixed-type
    comparison risk.
    """
    return idx.sort_values(
        ["a_pos", "b_pos"], na_position="last", kind="mergesort"
    ).reset_index(drop=True)


# ── overlap_indices ──────────────────────────────────────────────────

def overlap_indices(
    a: "RegionDataFrame",
    b: "RegionDataFrame",
    *,
    how: str = "inner",
    pad: int = 0,
    min_frac_a: float = 0.0,
    min_frac_b: float = 0.0,
    reciprocal: bool = False,
    same_strand: bool = False,
) -> pd.DataFrame:
    """Return ``(a_pos, b_pos, overlap_bases)`` for overlapping pairs.

    Parameters
    ----------
    a, b : RegionDataFrame
        The two region sets.  Must share the same ``ref``.
    how : {"inner", "left", "right", "outer", "anti"}
        Join type.  ``"anti"`` returns A rows with **no** match in B.
    pad : int
        Slack for overlap testing.  A pair matches when the edge-to-edge
        gap is **strictly less than** ``pad``.  ``pad=0`` is strict overlap
        (book-ended intervals do **not** match).  Equivalent to
        ``bedtools window -w pad``: gap 0 first matches at ``pad=1``,
        gap G first matches at ``pad=G+1``.
    min_frac_a, min_frac_b : float
        Minimum fraction of A (or B) that must be covered.
    reciprocal : bool
        bedtools ``-r``. If True, ``min_frac_a`` must be satisfied against
        **both** A and B, and ``min_frac_b`` is ignored. Requires
        ``min_frac_a > 0``.
    same_strand : bool
        If True, only match when both strands are in {"+", "-"} and equal.
        ``"."`` vs ``"."`` is **not** a match (bedtools ``-s`` convention).

    Returns
    -------
    DataFrame with columns ``a_pos``, ``b_pos``, ``overlap_bases``.
    ``a_pos`` and ``b_pos`` are 0-based row positions into *a* and *b*
    respectively, so ``a.iloc[result.a_pos]`` is always unambiguous —
    even when the input carries duplicate index labels (e.g. from
    ``bin_regions_into_windows``).
    For ``how="anti"``, ``b_pos`` is always ``pd.NA`` and
    ``overlap_bases`` is 0.
    """
    import bioframe

    if how not in _VALID_HOW:
        raise ValueError(
            f"how={how!r} is not valid; must be one of {sorted(_VALID_HOW)}"
        )

    # Validated at entry, not inside the fraction block -- that block is
    # guarded by `min_frac_a > 0 or min_frac_b > 0`, so a check placed there
    # never fires for the one case it exists to catch.
    if pad < 0:
        raise ValueError(f"pad must be >= 0, got {pad}")

    if reciprocal and min_frac_a <= 0:
        raise ValueError(
            "reciprocal=True requires min_frac_a > 0; it applies min_frac_a "
            "to both A and B (bedtools -r)"
        )

    _assert_same_ref(a, b)

    if len(a) == 0 or len(b) == 0:
        keep_a = how in ("left", "outer", "anti")
        keep_b = how in ("right", "outer")
        return _unmatched_pairs(
            range(len(a)) if keep_a else [],
            range(len(b)) if keep_b else [],
            "overlap_bases", 0,
        )

    # Pad: expand B intervals so a gap < pad still produces an overlap.
    # Half-open overlap: [a_start, a_stop) and [b_start, b_stop) overlap iff
    # b_start < a_stop AND a_start < b_stop.  Expanding B by `pad` on each
    # side makes a gap of G overlap iff G < pad — the `bedtools window -w`
    # convention.
    # Enter position space. Everything below indexes positionally, which is
    # correct BECAUSE of this line -- see _positional.
    a, b = _positional(a, b)

    b_orig_start = b["start"].values.copy()
    b_orig_stop = b["stop"].values.copy()
    if pad > 0:
        b = b.copy()
        b["start"] = b["start"] - pad
        b["stop"] = b["stop"] + pad

    result = bioframe.overlap(
        a, b,
        how="inner",
        return_index=True,
        return_overlap=True,
        return_input=False,
        cols1=_COLS,
        cols2=_COLS,
    )

    # Every row is a pair. The filters below remove pairs; the unmatched rows
    # are added only after them, from the pairs that survive.
    a_pos = result["index"].to_numpy(dtype=int)
    b_pos = result["index_"].to_numpy(dtype=int)
    if pad > 0:
        # Actual overlap against the original (un-expanded) B intervals.
        o_start = np.maximum(a["start"].values[a_pos], b_orig_start[b_pos])
        o_stop = np.minimum(a["stop"].values[a_pos], b_orig_stop[b_pos])
        overlap_bases = np.maximum(o_stop - o_start, 0)
    else:
        overlap_bases = (result["overlap_stop"] - result["overlap_start"]).to_numpy()
    idx = pd.DataFrame({
        "a_pos": pd.array(a_pos, dtype="Int64"),
        "b_pos": pd.array(b_pos, dtype="Int64"),
        "overlap_bases": pd.array(overlap_bases, dtype="Int64"),
    })

    if same_strand:
        idx = idx[_strand_mask(a, b, idx, same_strand=True)]

    if min_frac_a > 0 or min_frac_b > 0:
        a_lens = (a["stop"].values - a["start"].values)[
            idx["a_pos"].to_numpy(dtype=int)
        ]
        b_lens = (b_orig_stop - b_orig_start)[idx["b_pos"].to_numpy(dtype=int)]
        ob = idx["overlap_bases"].to_numpy(dtype=int)

        # bedtools `-r`: the fraction requirement applies reciprocally, i.e.
        # `min_frac_a` must be met against BOTH A and B. Without it the two
        # thresholds are independent.
        if reciprocal:
            keep = (ob >= (min_frac_a * a_lens)) & (ob >= (min_frac_a * b_lens))
        else:
            frac_a_ok = ob >= (min_frac_a * a_lens) if min_frac_a > 0 else True
            frac_b_ok = ob >= (min_frac_b * b_lens) if min_frac_b > 0 else True
            keep = frac_a_ok & frac_b_ok
        idx = idx[keep]

    # An A (or B) row whose every pair failed is unmatched, and appears once.
    lone = _unmatched_pairs(
        np.setdiff1d(np.arange(len(a)), idx["a_pos"].to_numpy(dtype=int))
        if how in ("left", "outer", "anti") else [],
        np.setdiff1d(np.arange(len(b)), idx["b_pos"].to_numpy(dtype=int))
        if how in ("right", "outer") else [],
        "overlap_bases", 0,
    )
    idx = lone if how == "anti" else pd.concat([idx, lone], ignore_index=True)

    return _deterministic_order(idx)


# ── overlaps ─────────────────────────────────────────────────────────

def overlaps(
    a: "RegionDataFrame",
    b: "RegionDataFrame",
    *,
    pad: int = 0,
    same_strand: bool = False,
) -> pd.Series:
    """Boolean mask: which rows of *a* overlap at least one row in *b*.

    The most-used operation in the family, which is why it has its own name
    rather than being spelled out at each call site.

    Computed **per row**, not per index label: when two rows share an index
    label and only one of them overlaps, only that row is True. The mask is
    built positionally, so the result does not depend on the caller's index.

    Parameters
    ----------
    a, b : RegionDataFrame
    pad : int
        Slack for overlap testing.  A pair matches when the gap is
        strictly less than ``pad``.  ``pad=0`` is strict overlap.
        See ``overlap_indices`` for the full convention.
    same_strand : bool
        If True, only match when both strands are in {"+", "-"} and equal.

    Returns
    -------
    pd.Series[bool], index-aligned to *a*, one entry per ROW of *a*.
    """
    idx = overlap_indices(a, b, how="inner", pad=pad, same_strand=same_strand)
    mask = np.zeros(len(a), dtype=bool)
    matched = idx["a_pos"].dropna()
    if len(matched):
        mask[matched.values.astype(int)] = True
    return pd.Series(mask, index=a.index, dtype=bool)


# ── nearest ──────────────────────────────────────────────────────────

def nearest(
    a: "RegionDataFrame",
    b: "RegionDataFrame",
    *,
    k: int = 1,
    ignore_overlaps: bool = False,
    direction: str | None = None,
    same_strand: bool = False,
) -> pd.DataFrame:
    """For each row in *a*, find the *k* nearest rows in *b*.

    Parameters
    ----------
    a, b : RegionDataFrame
    k : int
        Number of nearest neighbours to return per A row.  Each rank holds
        exactly one B row.  Among B rows at equal distance, the one with the
        lowest row position in *b* wins.  bedtools ``closest`` instead
        reports every tied B by default (``-t all``), so on tied input the
        two give different row counts.
    ignore_overlaps : bool
        If True, skip B intervals that overlap A.
    direction : {None, "upstream", "downstream"}
        Restrict the search to one side of each A row.  None means both.
        The side is relative to **A's strand**, as in bedtools
        ``closest -D a -id`` (upstream) / ``-D a -iu`` (downstream): on a
        ``"+"`` A, upstream is lower coordinates; on a ``"-"`` A, upstream
        is higher coordinates.  An A row with strand ``"."`` is treated as
        ``"+"``.  B's strand plays no part.  An overlapping B (distance 0)
        lies on neither side and is reported in both directions unless
        ``ignore_overlaps`` is set.
    same_strand : bool
        If True, search only B intervals on the same strand as the A row
        (bedtools ``closest -s``). A nearer opposite-strand B is skipped,
        not reported as a miss. Both strands must be in {"+", "-"}: an A
        row with strand ``"."`` matches nothing and comes back as one row
        with null ``b_pos`` and ``distance``, as does any A row with no
        same-strand B.

    Returns
    -------
    DataFrame with columns ``a_pos``, ``b_pos``, ``distance``.
    ``a_pos`` and ``b_pos`` are 0-based row positions.

    Distance follows the ``bedtools closest -d`` convention:
    0 for overlapping pairs, gap + 1 for non-overlapping (including
    book-ended, which get distance 1).  This makes ``distance == 0``
    unambiguously mean "overlapping".  Deliberately diverges from
    ``bioframe``, which returns the raw gap (0 for both overlapping
    and book-ended).
    """
    if direction not in (None, "upstream", "downstream"):
        raise ValueError(
            f"direction={direction!r} is not valid; must be None, "
            f"'upstream' or 'downstream'"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    _assert_same_ref(a, b)

    if len(a) == 0 or len(b) == 0:
        # Every A row has no neighbour: null b_pos and distance.
        return _unmatched_pairs(range(len(a)), [], "distance", pd.NA)

    # Enter position space -- same invariant as overlap_indices.
    a, b = _positional(a, b)

    bf_kwargs = dict(
        k=k,
        ignore_overlaps=ignore_overlaps,
        return_index=True,
        return_distance=True,
        return_input=False,
        cols1=_COLS,
        cols2=_COLS,
    )

    # Strand restricts the search, not the answer: bedtools `closest -s`
    # returns the nearest same-strand B even when an opposite-strand B is
    # nearer. So each A strand is searched against only the B rows it may
    # match.
    all_a = np.arange(len(a))
    all_b = np.arange(len(b))
    if same_strand:
        a_strand = _strand_values(a)
        b_strand = _strand_values(b)
        groups = [
            (all_a[a_strand == s], all_b[b_strand == s]) for s in ("+", "-")
        ]
        # "." / missing strand matches nothing under bedtools -s, not even
        # another "."; those A rows come back as unmatched null rows.
        groups.append((all_a[(a_strand != "+") & (a_strand != "-")], all_b[:0]))
    else:
        groups = [(all_a, all_b)]

    # Direction is relative to A's strand (bedtools `closest -D a`): on a
    # "-" A, upstream is HIGHER coordinates. bioframe's `direction_col`
    # orients every A row whose strand is not "-" as "+", which is how
    # bedtools -D a treats "."; the bedtools differentials pin this. It reads
    # the strand from _strand_values, so a frame without a strand column is
    # all "." and uses genomic orientation.
    if direction is not None:
        upstream = direction == "upstream"
        bf_kwargs.update(ignore_downstream=upstream, ignore_upstream=not upstream,
                         direction_col="strand")
        a = a.assign(strand=_strand_values(a))

    idx = pd.concat(
        [_closest_subset(a, b, a_rows, b_rows, bf_kwargs)
         for a_rows, b_rows in groups],
        ignore_index=True,
    )

    # ── bedtools distance convention ──────────────────────────────────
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
    has_match = idx["b_pos"].notna()
    if has_match.any():
        a_pos_vals = idx.loc[has_match, "a_pos"].values.astype(int)
        b_pos_vals = idx.loc[has_match, "b_pos"].values.astype(int)
        a_starts = a["start"].values[a_pos_vals]
        a_stops = a["stop"].values[a_pos_vals]
        b_starts = b["start"].values[b_pos_vals]
        b_stops = b["stop"].values[b_pos_vals]
        truly_overlaps = (a_starts < b_stops) & (b_starts < a_stops)
        # Non-overlapping pairs: distance = gap + 1
        adjustment = np.where(truly_overlaps, 0, 1)
        idx.loc[has_match, "distance"] = (
            idx.loc[has_match, "distance"].values + adjustment
        )

    return _deterministic_order(idx)


def _closest_subset(a, b, a_rows, b_rows, bf_kwargs) -> pd.DataFrame:
    """``bioframe.closest`` of ``a[a_rows]`` against ``b[b_rows]``.

    *a_rows* and *b_rows* are ascending position arrays into the positional
    frames *a* and *b*; the result's ``a_pos``/``b_pos`` are mapped back to
    those positions. Keeping the subsets in ascending order preserves
    bioframe's lowest-index tie-break. An A row with no candidate B comes
    back with null ``b_pos`` and ``distance``.
    """
    import bioframe

    if len(a_rows) == 0 or len(b_rows) == 0:
        return _unmatched_pairs(a_rows, [], "distance", pd.NA)

    result = bioframe.closest(
        a.iloc[a_rows].reset_index(drop=True),
        b.iloc[b_rows].reset_index(drop=True),
        **bf_kwargs,
    )
    b_local = pd.array(result["index_"], dtype="Int64")
    b_pos = pd.array([pd.NA] * len(result), dtype="Int64")
    found = ~b_local.isna()
    b_pos[found] = b_rows[b_local[found].to_numpy(dtype=int)]
    return pd.DataFrame({
        "a_pos": pd.array(
            a_rows[result["index"].to_numpy(dtype=int)], dtype="Int64"
        ),
        "b_pos": b_pos,
        "distance": pd.array(result["distance"], dtype="Int64"),
    })


# ── cluster ──────────────────────────────────────────────────────────

def cluster(
    a: "RegionDataFrame",
    b: "RegionDataFrame | None" = None,
    *,
    min_dist: int | None = 0,
    same_strand: bool = False,
) -> pd.Series:
    """Label connected components among overlapping intervals.

    Parameters
    ----------
    a : RegionDataFrame
        The primary region set.  When *b* is None, clusters within *a*.
    b : RegionDataFrame or None
        If given, compute transitive clustering across both frames.
        The returned Series is aligned to *a* (labels for *b* are
        not returned; use the two-frame form when you need to know which
        A-intervals are transitively connected *through* B).
    min_dist : int or None
        Join distance.  ``min_dist=0`` joins book-ended intervals
        (``bedtools merge -d 0``).  ``min_dist=N`` joins when the gap is
        ``<= N``.  ``min_dist=None`` joins only genuinely overlapping
        intervals (book-ended stay separate).  Passed straight through to
        ``bioframe.cluster``.
    same_strand : bool
        If True, only connect same-strand intervals. A row whose strand is
        not ``+``/``-`` belongs to no cluster and gets a null label, as
        ``bedtools cluster -s`` leaves it out.

    Returns
    -------
    pd.Series[int], index-aligned to *a*. Nullable ``Int64`` when
    *same_strand* is True.
    """
    _check_min_dist(min_dist)

    if b is not None:
        _assert_same_ref(a, b)

    # Empty input: bioframe cannot cluster zero rows.
    if len(a) == 0:
        return pd.Series([], index=a.index, name="cluster",
                         dtype="Int64" if same_strand else "int64")

    df = a if b is None else pd.concat([
        a[list(_COLS) + (["strand"] if "strand" in a.columns else [])].reset_index(drop=True),
        b[list(_COLS) + (["strand"] if "strand" in b.columns else [])].reset_index(drop=True),
    ], ignore_index=True)

    labels = _cluster_df(df, min_dist, same_strand)[:len(a)]

    if same_strand:
        # Unstranded rows belong to no cluster (bedtools `cluster -s`).
        return pd.Series(
            pd.array(np.where(labels == -1, None, labels), dtype="Int64"),
            index=a.index, name="cluster",
        )
    return pd.Series(labels, index=a.index, name="cluster")


def _check_min_dist(min_dist):
    """Reject a negative ``min_dist`` with OUR message, not bioframe's.

    bioframe already rejects it, so this is not a behaviour fix — it is an
    error-surface fix. Without it the caller sees
    ``min_dist>=0 currently required``, which is bioframe's wording: it leaks
    the backend through our API, contradicts the rule that backend arguments
    never appear in our signatures, reads inconsistently beside ``pad``'s
    message, and would change under us if bioframe reworded it.
    """
    if min_dist is not None and min_dist < 0:
        raise ValueError(
            f"min_dist must be >= 0 or None, got {min_dist}. "
            f"Use min_dist=None for strictly-overlapping-only."
        )


def _cluster_df(df, min_dist, same_strand):
    """Assign connected-component labels to rows of *df*.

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
    why the loop below iterates only ``+`` and ``-``.

    Under ``same_strand`` an unstranded row (``.``, ``None``, or no strand
    column at all) gets the label ``-1``: it belongs to no cluster.
    ``bedtools merge -s`` and ``cluster -s`` drop such rows from their output
    (verified on 2.31.1), so ``merge`` drops them and ``cluster`` reports a
    null label.
    """
    import bioframe

    if same_strand:
        labels = np.full(len(df), -1, dtype=int)
        strands = _strand_values(df)
        offset = 0
        for strand_val in ("+", "-"):
            mask = strands == strand_val
            if not mask.any():
                continue
            sub = df[mask].copy()
            result = bioframe.cluster(
                sub.reset_index(drop=True), min_dist=min_dist, cols=_COLS,
            )
            sub_labels = result["cluster"].values
            labels[mask] = sub_labels + offset
            offset += sub_labels.max() + 1 if len(sub_labels) > 0 else 0
        return labels
    else:
        result = bioframe.cluster(
            df.reset_index(drop=True), min_dist=min_dist, cols=_COLS,
        )
        return result["cluster"].values


# ── merge ────────────────────────────────────────────────────────────

def merge(
    a: "RegionDataFrame",
    *,
    min_dist: int | None = 0,
    same_strand: bool = False,
) -> "RegionDataFrame":
    """Merge overlapping (or within-distance) intervals.

    Parameters
    ----------
    a : RegionDataFrame
    min_dist : int or None
        Join distance.  ``min_dist=0`` merges book-ended intervals
        (``bedtools merge -d 0``).  ``min_dist=N`` merges when the gap is
        ``<= N``.  ``min_dist=None`` merges only genuinely overlapping
        intervals (book-ended do **not** merge).  Passed straight through
        to ``bioframe.cluster``.
    same_strand : bool
        If True, only merge intervals on the same strand, and report that
        strand. A row whose strand is not ``+``/``-`` is dropped, as
        ``bedtools merge -s`` drops it. If False, every output strand is ``.``.

    Returns
    -------
    A new ``RegionDataFrame`` with merged intervals, sorted by contig/start.
    """
    from fragmentomics_tools.dataframe import RegionDataFrame

    _check_min_dist(min_dist)

    if len(a) == 0:
        # Empty input: bioframe cannot cluster zero rows.
        empty = pd.DataFrame({
            "contig": pd.Series([], dtype=object),
            "start": pd.Series([], dtype="int64"),
            "stop": pd.Series([], dtype="int64"),
        })
        return RegionDataFrame(empty, ref=_ref(a))

    labels = _cluster_df(
        a[list(_COLS) + (["strand"] if "strand" in a.columns else [])],
        min_dist,
        same_strand,
    )

    df = a[list(_COLS)].copy()
    if same_strand and "strand" in a.columns:
        df["strand"] = a["strand"].values
    df["_cluster"] = labels
    if same_strand:
        # Unstranded rows belong to no cluster: drop them (bedtools merge -s).
        df = df[df["_cluster"] != -1]

    group_cols = ["_cluster"]
    agg = {"contig": "first", "start": "min", "stop": "max"}
    if same_strand and "strand" in df.columns:
        agg["strand"] = "first"

    result = df.groupby(group_cols, sort=False).agg(agg).reset_index(drop=True)
    result = result.sort_values(["contig", "start", "stop"]).reset_index(drop=True)

    return RegionDataFrame(result, ref=_ref(a))


# ── .intervals accessor ──────────────────────────────────────────────

# Every public function above whose first argument is a frame. A new one
# becomes an accessor method by adding its name here.
_ACCESSOR_FUNCTIONS = ("overlaps", "overlap_indices", "nearest", "merge", "cluster")


def _bind(fn):
    @functools.wraps(fn)
    def method(self, *args, **kwargs):
        return fn(self._frame, *args, **kwargs)
    # help() and inspect.signature show the free function's signature with
    # its first argument replaced by ``self``, which binding then drops.
    sig = inspect.signature(fn)
    self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    method.__signature__ = sig.replace(
        parameters=[self_param, *list(sig.parameters.values())[1:]]
    )
    return method


@pd.api.extensions.register_dataframe_accessor("intervals")
class IntervalsAccessor:
    """Interval operations on any frame with ``contig``/``start``/``stop``.

    ``df.intervals.f(*args, **kwargs)`` is ``intervals.f(df, *args, **kwargs)``
    for every function in this module that takes a frame first. Works on a
    plain ``DataFrame`` and on a ``RegionDataFrame``.

    >>> import pandas as pd
    >>> a = pd.DataFrame({"contig": ["chr1", "chr1"], "start": [0, 50],
    ...                   "stop": [10, 60]})
    >>> b = pd.DataFrame({"contig": ["chr1"], "start": [5], "stop": [8]})
    >>> a.intervals.overlaps(b).tolist()
    [True, False]
    >>> a.intervals.overlapping(b)
      contig  start  stop
    0   chr1      0    10
    """

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def overlapping(self, *others, **kwargs) -> pd.DataFrame:
        """Rows of this frame that overlap every frame in *others*.

        Each surviving row appears once, however many rows of each other
        frame it overlaps. The result keeps this frame's type, columns,
        index and row order. With no *others* it is a copy of this frame.

        This is a subset, not ``bedtools intersect``: rows are returned
        whole, never clipped to the overlapping part.

        Parameters
        ----------
        *others : RegionDataFrame or DataFrame
        **kwargs
            Passed to ``overlaps`` for each frame, e.g. ``same_strand=True``
            or ``pad``.
        """
        mask = np.ones(len(self._frame), dtype=bool)
        for other in others:
            mask &= overlaps(self._frame, other, **kwargs).to_numpy()
        return self._frame.iloc[np.flatnonzero(mask)].copy()


for _name in _ACCESSOR_FUNCTIONS:
    setattr(IntervalsAccessor, _name, _bind(globals()[_name]))
del _name
