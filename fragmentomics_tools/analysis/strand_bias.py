from __future__ import annotations

import math
import itertools
from collections import defaultdict
from typing import TYPE_CHECKING, Tuple

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from fragmentomics_tools.dataframe import DataFrameBase


def cov_score(x):
    return np.sum(x)


def _dedup_then_orient(fa):
    """Drop duplicate fragments in genomic order, then orient.

    The strand-blind dedup key keeps the first fragment of each duplicate
    group, and orientation reverses fragment order, so deduplicating after
    orientation would let the gene's strand decide which fragment of an
    opposite-strand pair survives. An already-oriented
    ``RegionFragmentArray`` is returned to genomic order first. Any other
    array is deduplicated as it is.
    """
    from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray
    if not isinstance(fa, RegionFragmentArray):
        return fa.drop_duplicate_fragments()
    if fa.is_flipped:
        fa = fa.reverse_strand()
    return fa.drop_duplicate_fragments().make_data_direction_match_strand()


def calc_tss_cov_bias(fa, *, fl_frac, offset=2000):
    """Sense and antisense midpoint coverage downstream of a TSS.

    The TSS sits at ``length // 2``. Coverage counts fragment midpoints at
    least ``offset`` bases downstream of it, in the gene's 5' -> 3'
    direction.

    Duplicate fragments (strand-blind key) are dropped in genomic order, and
    then a ``RegionFragmentArray`` on a "+" or "-" region is oriented with
    ``make_data_direction_match_strand()``; an already-oriented input gives
    the same result. Orientation swaps fragment strand labels, so
    afterwards fragment strand "+" is sense and "-" is antisense, and no
    further swap is needed. Any other array (for example a merged
    ``FragmentArray``) must already be oriented.

    Returns a Series with ``anti_sense_cov`` and ``sense_cov``.
    """
    return _tss_cov(_dedup_then_orient(fa), fl_frac, offset)


def _tss_cov(fa, fl_frac, offset):
    """``calc_tss_cov_bias`` on an array already deduplicated and oriented."""
    _fa = fa.subset_fragment_lengths(*fl_frac)
    tss_pos = _fa.length//2
    anti_sense_cov = cov_score(
        _fa.subset_by_fragment_strand('-').get_midpoint_coverage_array()[tss_pos+offset:]
    )
    sense_cov = cov_score(
        _fa.subset_by_fragment_strand('+').get_midpoint_coverage_array()[tss_pos+offset:]
    )
    return pd.Series(dict(anti_sense_cov=anti_sense_cov, sense_cov=sense_cov))


def calc_gene_cov_bias(
    fa,
    fl_frac: Tuple[int, int],
    offset: int = 0,
) -> pd.Series:
    """
    Compute strand-specific coverage bias for a single gene's fragment array.

    Parameters
    ----------
    fa
        Duplicate fragments (strand-blind key) are dropped in genomic order,
        and then a ``RegionFragmentArray`` on a "+" or "-" region is oriented
        with ``make_data_direction_match_strand()``; an already-oriented
        input gives the same result. Orientation swaps fragment strand
        labels, so afterwards fragment strand "+" is sense and "-" is
        antisense, and no further swap is needed. Any other array must
        already be oriented.
    fl_frac : (int, int)
        Fragment length bounds (inclusive, exclusive) to keep, e.g. (40, 60).
    offset : int
        Number of bases to trim from the gene's 5' end of the midpoint
        coverage array before summarizing with `cov_score`. This is used to
        ignore coverage near the TSS or gene boundary.

    Returns
    -------
    pandas.Series
        Series with two entries:
          - 'anti_sense_cov'
          - 'sense_cov'

        Values are already corrected for the gene's strand, so that
        "anti_sense" is always the template strand and "sense" the coding
        strand, regardless of whether `fa.strand` is '+' or '-'.

    Notes
    -----
    This function relies on an external `cov_score` function, which should
    take a 1D coverage array and return a scalar (e.g. mean coverage in the
    region of interest).
    """
    _fa = _dedup_then_orient(fa).subset_fragment_lengths(*fl_frac)

    # Negative-strand (rev / anti-sense) coverage
    _fa_neg = _fa.subset_by_fragment_strand('-')
    neg_cov_arr = _fa_neg.get_midpoint_coverage_array()[offset:]
    post_neg_cov = cov_score(neg_cov_arr)

    # Positive-strand (fwd / sense) coverage
    _fa_pos = _fa.subset_by_fragment_strand('+')
    pos_cov_arr = _fa_pos.get_midpoint_coverage_array()[offset:]
    post_pos_cov = cov_score(pos_cov_arr)

    return pd.Series(
        {
            "anti_sense_cov": post_neg_cov,
            "sense_cov": post_pos_cov,
        }
    )


def make_gene_score(
    srdf: DataFrameBase,
    label: str,
    fl_bnd: Tuple[int, int],
    exp_bnd: Tuple[float, float],
    offset: int,
) -> float:
    """
    Compute strand-bias score for one (label, fragment-length bin, expression bin).

    Parameters
    ----------
    srdf : DataFrameBase
        Long-format sample-by-gene dataframe with at least:
          - 'label' (protocol / condition)
          - 'expression' (expression value, same units as exp_bnd)
          - 'strand' (gene strand, '+' or '-')
          - 'fragment_array' (FragmentArray-like object per row)
    label : str
        Protocol / condition name (e.g. 'Double Stranded Protocol').
    fl_bnd : (int, int)
        Fragment length bin, e.g. (40, 60).
    exp_bnd : (float, float)
        Expression bin (lower, upper), e.g. (0.1, 1).
    offset : int
        Passed through to `calc_gene_cov_bias`.

    Returns
    -------
    float
        Strand bias score:
            (anti_sense_cov - sense_cov) / (anti_sense_cov + sense_cov)

        Aggregated across all genes in this (label, fl_bnd, exp_bnd) bin.
    """
    le, ue = exp_bnd

    # Subset to this label / expression window and plus-strand entries
    # (fa.strand encodes gene orientation; this avoids double-counting).
    sub_df = srdf.query(
        "expression >= @le and expression < @ue and label == @label and strand == '+'"
    )

    if sub_df.empty:
        return float("nan")

    # Sum anti- and sense coverage across all fragment arrays in this bin
    cov_sums = sub_df.fragment_array.apply(
        lambda fa: calc_gene_cov_bias(fa, fl_bnd, offset)
    ).sum(axis=0)

    anti = cov_sums["anti_sense_cov"]
    sense = cov_sums["sense_cov"]
    denom = sense + anti

    if denom == 0:
        return float("nan")

    score = (anti - sense) / denom
    return float(score)


def make_gene_body_exp_vs_bias_df(
    gene_body_srdf: DataFrameBase,
    label_col: str | None = "label",
    exp_col: str = "expression",
    fl_bnds=None,
    n_exp_bins: int = 5,
) -> pd.DataFrame:
    """
    Compute gene-body strand-bias scores across expression and fragment-length bins.

    Parameters
    ----------
    gene_body_srdf : DataFrameBase
        Dataframe with per-gene fragment arrays and metadata. Must contain:
          - 'label'          : protocol / condition name
          - 'expression'     : numeric expression value
          - 'strand'         : '+' or '-'
          - 'fragment_array' : FragmentArray-like object
    offset : int
        Position offset to apply when summarizing midpoint coverage
        (see `calc_gene_cov_bias`).
    exp_bnds : iterable of (float, float), optional
        Expression bins (lower, upper). By default:
        (0, 0.01), (0.01, 0.1), (0.1, 1), (1, 10), (10, 100), (100, 1000).

    Returns
    -------
    pandas.DataFrame
        A matrix of strand-bias scores indexed by log10(expression upper bound),
        with columns forming a MultiIndex (label, fl_bnd):

            index  -> log10(exp upper bound)
            cols   -> (label, (fl_min, fl_max))

        Values are:
            (anti_sense_cov - sense_cov) / (anti_sense_cov + sense_cov)

        summed across all genes in the given bin.
    """
    if fl_bnds is None:
        # Fragment-length bins: 20–90 bp (10-bp bins) + 90–120.
        fl_edges = list(range(20, 100, 10)) + [120]
        fl_bnds = list(zip(fl_edges[:-1], fl_edges[1:]))

    expr = gene_body_srdf[exp_col].astype(float)
    exp_bnds = np.quantile(expr, [0.] + list(np.linspace(0.5, 1, n_exp_bins)))
    exp_bnds = [(x, y) for x, y in zip(exp_bnds[:-1], exp_bnds[1:])]

    exp_bnds = (
        (0, 0.01),
        (0.01, 0.1),
        (0.1, 1),
        (1, 10),
        (10, 100),
        (100, 1000),
    )

    labels = gene_body_srdf.label.unique().tolist()

    # Build all (label, fl_bnd, exp_bnd) combinations
    from fragmentomics_tools.dataframe import DataFrameBase

    design = DataFrameBase(
        list(itertools.product(labels, fl_bnds, exp_bnds)),
        columns=["label", "fl_bnd", "exp_bnd"],
    )

    # Compute scores, in parallel if DataFrameBase.parallel_apply supports it
    scores = design.parallel_apply(
        lambda row: make_gene_score(
            gene_body_srdf,
            label=row[label_col],
            fl_bnd=row.fl_bnd,
            exp_bnd=row.exp_bnd,
            offset=offset,
        )
    )

    scores = scores[0].rename("score")
    scored_design = pd.concat([design, scores], axis=1)

    # Pivot into a 2D matrix: rows = expression bin, columns = (label, fl_bnd)
    bias_matrix = scored_design.pivot(
        index="exp_bnd",
        columns=[label_col, "fl_bnd"],
        values="score",
    )

    # Replace expression-bin tuples with log10 of the *upper* bound
    bias_matrix.index = [math.log10(ub+1e-300) for (_, ub) in bias_matrix.index.values]
    bias_matrix.index.name = "log10_exp_upper"

    return bias_matrix


def make_tss_exp_vs_bias_df(
    tss_srdf: pd.DataFrame,
    label_col: str | None = "label",
    exp_col: str = "expression",
    fl_bnds=None,
    n_exp_bins: int = 5,
):
    """
    Computes TSS strand bias scores across bins of gene expression and
    bins of fragment length.
    """

    # -----------------------
    # 1. Build adaptive expression bins
    # -----------------------
    expr = tss_srdf[exp_col].astype(float)
    if False:
        exp_bnds = np.quantile(expr, [0.] + list(np.linspace(0.5, 1, n_exp_bins)))
        exp_bnds = [(max(x, 1e-6), y) for x, y in zip(exp_bnds[:-1], exp_bnds[1:])]
    else:
        exp_bnds = list(np.quantile(expr, [0., 0.5]))
        exp_bnds.extend(np.linspace(exp_bnds[-1], np.quantile(expr, 0.90), 3))
        exp_bnds.append(expr.max())
        exp_bnds = list(zip(exp_bnds[:-1], exp_bnds[1:]))

    exp_bnds = (
        (0, 0.01),
        (0.01, 0.1),
        (0.1, 1),
        (1, 10),
        (10, 100),
        (100, 1000),
    )

    # -----------------------
    # 2. Fragment-length bins
    # -----------------------
    if fl_bnds is None:
        _ = list(range(20, 100, 10)) + [120]
        fl_bnds = list(zip(_[:-1], _[1:]))

    # -----------------------
    # 3. Labels: optional
    # -----------------------
    if label_col is None:
        label_values = [None]
    else:
        label_values = tss_srdf[label_col].unique()

    res = defaultdict(list)
    for label in label_values:
        if label_col is None:
            sub = tss_srdf
            label_key = "all"
        else:
            sub = tss_srdf[tss_srdf[label_col] == label]
            label_key = label

        if sub.empty:
            continue

        for le, ue in exp_bnds:
            mask = (
                (sub[exp_col] >= le) &
                (sub[exp_col] < ue) &
                (sub["strand"] == "+")
            )
            sub_bin = sub.loc[mask]

            if sub_bin.empty:
                for fl_bnd in fl_bnds:
                    res[(label_key, fl_bnd)].append(np.nan)
                continue

            # Deduplicate each gene on its own: once merged into one local
            # window, fragments of different genes at the same offsets would
            # share a dedup key.
            from fragmentomics_tools.fragment_array import merge_fragment_arrays
            fa = merge_fragment_arrays(
                [_dedup_then_orient(gene_fa) for gene_fa in sub_bin["fragment_array"]]
            )

            for fl_bnd in fl_bnds:
                sub_df = _tss_cov(fa, fl_bnd, 2000)

                # Ensure we treat sense/antisense as scalars
                # (works whether sub_df is a Series or 1-row DataFrame)
                if isinstance(sub_df, pd.Series):
                    sense = float(sub_df["sense_cov"])
                    anti = float(sub_df["anti_sense_cov"])
                else:
                    sense = float(sub_df["sense_cov"].iloc[0])
                    anti = float(sub_df["anti_sense_cov"].iloc[0])

                denom = sense + anti
                if denom == 0:
                    score = np.nan
                else:
                    score = (anti - sense) / denom

                res[(label_key, fl_bnd)].append(score)

    df = pd.DataFrame(res)
    df.index = [np.log10(ue) for (_, ue) in exp_bnds]
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["label", "fl_bnd"])

    return df
