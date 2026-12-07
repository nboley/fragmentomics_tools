"""Audit mutants, applied in-process before pytest.main. Never edits a file.

Usage: python mutants.py <mutant> <pytest node ids...>
"""
import sys

import numpy as np

sys.path.insert(0, "/efs/analytics/nathanboley/em_evidence/version_2/test_audit_4a_ii/src")

from fragmentomics_tools import geometry  # noqa: E402
from fragmentomics_tools.annotation import AnnotationCannotFollowError  # noqa: E402
from fragmentomics_tools.dataframe import RegionDataFrame  # noqa: E402

mutant = sys.argv[1]
orig_apply = geometry._apply_geometry

if mutant == "liftover_always_refuses":
    # The guard fires on every frame, annotated or not.
    def lift_over(self, new_ref, *a, **k):
        raise AnnotationCannotFollowError("fragment_array", "lift_over", "mutant")
    RegionDataFrame.lift_over = lift_over

elif mutant == "report_last_offender":
    # Refusal names the LAST offending row instead of the first.
    src = geometry._apply_geometry

    def _apply_geometry(rdf, compute, method):
        columns = geometry._positional_columns(rdf)
        if not columns:
            return compute(rdf)
        old_start, old_stop = rdf["start"].to_numpy(), rdf["stop"].to_numpy()
        work = rdf.copy()
        work[geometry._PARENT_POS] = np.arange(len(rdf))
        out = compute(work)
        parent = out[geometry._PARENT_POS].to_numpy()
        out = out.drop(columns=[geometry._PARENT_POS])
        ns, ne = out["start"].to_numpy(), out["stop"].to_numpy()
        contained = (ns >= old_start[parent]) & (ne <= old_stop[parent])
        if not contained.all():
            for col, cw in columns:
                if cw:
                    continue
                i = int(len(contained) - 1 - np.argmin(contained[::-1]))
                p = int(parent[i])
                raise AnnotationCannotFollowError(
                    col, method,
                    f"output row {i} (index {out.index.tolist()[i]!r}) "
                    f"{out['contig'].iloc[i]}:{ns[i]}-{ne[i]} leaves its input "
                    f"row's span {rdf['contig'].iloc[p]}:{old_start[p]}-{old_stop[p]}")
        regions = list(out.iter_regions())
        for col, _ in columns:
            out[col] = [v.on_resize(r) if isinstance(v, geometry.PositionalAnnotation)
                        else v for v, r in zip(out[col], regions)]
        return out
    geometry._apply_geometry = _apply_geometry

elif mutant.startswith("no_hook_for_"):
    # Containment still runs; the hook is skipped for one method, so a
    # contained move leaves annotations at their old extent.
    target = mutant[len("no_hook_for_"):]

    def _apply_geometry(rdf, compute, method):
        if method != target:
            return orig_apply(rdf, compute, method)
        cols = geometry._positional_columns(rdf)
        out = orig_apply(
            rdf.drop(columns=[c for c, _ in cols]) if cols else rdf, compute, method)
        if cols:
            # Re-run containment by calling the original with can_widen
            # columns only would be complex; instead refuse via the original
            # on a probe, then return stale annotations.
            orig_apply(rdf, compute, method)  # raises if it must refuse
            work = rdf.copy()
            work[geometry._PARENT_POS] = np.arange(len(rdf))
            stale = compute(work)
            out = stale.drop(columns=[geometry._PARENT_POS])
        return out
    geometry._apply_geometry = _apply_geometry

elif mutant == "first_column_only":
    # Discovery reports only the first annotation column: a second column
    # is neither checked for containment nor hooked.
    orig_cols = geometry._positional_columns
    geometry._positional_columns = lambda rdf: orig_cols(rdf)[:1]

elif mutant == "refusal_keyed_on_first_column":
    # Containment refusal decided by the FIRST column's can_widen only.
    orig_cols = geometry._positional_columns

    def _positional_columns(rdf):
        cols = orig_cols(rdf)
        return [(c, cols[0][1]) for c, _ in cols] if cols else cols
    geometry._positional_columns = _positional_columns

else:
    raise SystemExit(f"unknown mutant {mutant}")

import pytest  # noqa: E402

sys.exit(pytest.main(["-p", "no:cacheprovider", "-q", "--no-header",
                      "-rN", *sys.argv[2:]]))
