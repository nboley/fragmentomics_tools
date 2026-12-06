"""U6 (intervals.py): dead parameter, one how-mapping, one drop-or-null helper,
one coordinate-column helper. Overlap-base arithmetic is NOT touched (see PLAN:
the pad>0 / pad==0 branches differ on right/outer rows)."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/intervals.py"
s = p.read_text()
reps = [
# _strand_mask: every caller passes same_strand=True.
("""def _strand_mask(a, b, idx, same_strand: bool) -> pd.Series:
    \"\"\"Return a boolean mask selecting rows that satisfy the strand constraint.

    When *same_strand* is False every row passes.  When True, rows match
    only when both strands are in {"+", "-"} and are equal.  In particular,""",
 """def _strand_mask(a, b, idx) -> pd.Series:
    \"\"\"Boolean mask, aligned to *idx*: both strands in {"+", "-"} and equal.

    In particular,"""),
("""    if not same_strand:
        return pd.Series(True, index=idx.index)

    # Positional""", """    # Positional"""),
("_strand_mask(a, b, matched_rows, same_strand=True)", "_strand_mask(a, b, matched_rows)"),
("_strand_mask(a, b, idx[has_match], same_strand=True)", "_strand_mask(a, b, idx[has_match])"),
# how -> bioframe how
("""    bf_how = how
    if how == "anti":
        bf_how = "left"
    elif how == "outer":
        bf_how = "outer"

    result = bioframe.overlap(
        a, b,
        how=bf_how,""", """    result = bioframe.overlap(
        a, b,
        how="left" if how == "anti" else how,"""),
# drop-or-null, twice
("""        fail_mask = has_overlap & ~strand_ok.reindex(idx.index, fill_value=True)
        if how in ("inner", "right"):
            idx = idx[~fail_mask]
        else:
            idx.loc[fail_mask, "b_pos"] = pd.NA
            idx.loc[fail_mask, "overlap_bases"] = 0
        has_overlap = idx["b_pos"].notna()""", """        fail_mask = has_overlap & ~strand_ok.reindex(idx.index, fill_value=True)
        idx = _drop_or_unmatch(idx, fail_mask, how)
        has_overlap = idx["b_pos"].notna()"""),
("""        fail = has_overlap.copy()
        fail[has_overlap] = ~keep
        if how in ("inner", "right"):
            idx = idx[~fail]
        else:
            idx.loc[fail, "b_pos"] = pd.NA
            idx.loc[fail, "overlap_bases"] = 0
        has_overlap = idx["b_pos"].notna()""", """        fail = has_overlap.copy()
        fail[has_overlap] = ~keep
        idx = _drop_or_unmatch(idx, fail, how)
        has_overlap = idx["b_pos"].notna()"""),
("""# ── overlap_indices ──────────────────────────────────────────────────
""", """def _drop_or_unmatch(idx, fail, how):
    \"\"\"Remove failing pairs: drop the row (inner/right) or keep A unmatched.\"\"\"
    if how in ("inner", "right"):
        return idx[~fail]
    idx.loc[fail, "b_pos"] = pd.NA
    idx.loc[fail, "overlap_bases"] = 0
    return idx


# ── overlap_indices ──────────────────────────────────────────────────
"""),
# coordinate columns (+ strand when present), three sites
("""def _check_min_dist(min_dist):""", """def _coord_cols(df):
    return list(_COLS) + (["strand"] if "strand" in df.columns else [])


def _check_min_dist(min_dist):"""),
("""    df = a if b is None else pd.concat([
        a[list(_COLS) + (["strand"] if "strand" in a.columns else [])].reset_index(drop=True),
        b[list(_COLS) + (["strand"] if "strand" in b.columns else [])].reset_index(drop=True),
    ], ignore_index=True)""", """    df = a if b is None else pd.concat([
        a[_coord_cols(a)].reset_index(drop=True),
        b[_coord_cols(b)].reset_index(drop=True),
    ], ignore_index=True)"""),
("""    labels = _cluster_df(
        a[list(_COLS) + (["strand"] if "strand" in a.columns else [])],
        min_dist,
        same_strand,
    )
""", """    labels = _cluster_df(a[_coord_cols(a)], min_dist, same_strand)
"""),
("""    group_cols = ["_cluster"]
    agg = {"contig": "first", "start": "min", "stop": "max"}
    if same_strand and "strand" in df.columns:
        agg["strand"] = "first"

    result = df.groupby(group_cols, sort=False)""", """    agg = {"contig": "first", "start": "min", "stop": "max"}
    if "strand" in df.columns:
        agg["strand"] = "first"

    result = df.groupby(["_cluster"], sort=False)"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
p.write_text(s)
print("u6 ok")
