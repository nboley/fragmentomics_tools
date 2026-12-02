#!/usr/bin/env python
"""Capture real-data orientation facts for fragment arrays.

Pins the no-autoflip behaviour of ``RegionFragmentArray.from_fragments_h5``
and the fragment-array coupling in ``SampleAndRegionDataFrame``'s geometry
overrides (``resize_regions``, ``bin_regions_into_windows``).

What is committed:
  - The manifest (counts + digests), in test/fixtures/orientation_manifest.tsv.

Why this exists:
  ``from_fragments_h5`` returns fragment data in genomic order regardless of
  the region's strand.  Orientation is deferred to the consumer layer via
  ``reverse_strand()`` or ``make_data_direction_match_strand()``.

  This manifest detects coupling breaks on real data, where the synthetic
  in-process tests have already failed to catch seven defects.

Captured facts:
  Per region (20 regions, all from CTCF sites):
    - load with strand="+", strand="-", strand="." (strandless)
    - fragment count, coordinate digest, is_flipped (always False)
    - no-autoflip invariant: minus load matches strandless load
  SRDF coupling:
    - attach fragments to a stranded region set
    - resize_regions (shrink) — fragment arrays must follow
    - bin_regions_into_windows — fragment arrays must subset correctly

Usage:
  PYTHONPATH=/home/nathanboley/src/fragmentomics_tools/.claude/worktrees/f10-test-fix \\
    /home/nathanboley/miniconda3/envs/biomarker_env/bin/python \\
    scripts/capture_orientation_fixtures.py \\
      --out test/fixtures/orientation_manifest.tsv

  The frozen SRDF differential reference (Phase 4a-i) is a separate file:
    ... scripts/capture_orientation_fixtures.py \\
      --srdf-out test/fixtures/srdf_differential_manifest.tsv
  Regenerate it only for a movement you have investigated and can explain.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fragmentomics_tools.region import Region
from fragmentomics_tools.fragment_array.fragment_array import RegionFragmentArray
from fragmentomics_tools.dataframe import RegionDataFrame, SampleAndRegionDataFrame

EFS = Path("/efs/analytics")
H5_PATH = (
    EFS / "nathanboley/biomarker-projects/data_cache/DC4-16709"
    / "764d5ce67737e478b927fc0ef17f2df1-86-AC-124104-Lib1_DC4-16709_S22.hg38.fragments.h5"
)
CTCF_SRC = EFS / "lily/ssDNA/top_1000_TF/CTCF.hg38.bed"

N_REGIONS = 20
REGION_SIZE = 2048
RNG_SEED = 42


def _sha_array(arr):
    """SHA256 digest of a numpy array, order-sensitive."""
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _sha_str(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def rfa_digest(rfa):
    """Deterministic digest of a RegionFragmentArray's content and order.

    Hashes starts_0, stops_0, fragment_strands (if present), is_flipped,
    region coordinates, and n_fragments — all order-sensitive.
    """
    parts = [
        _sha_array(rfa.starts_0),
        _sha_array(rfa.stops_0),
        str(rfa.is_flipped),
        str(len(rfa.starts_0)),
        f"{rfa.region.chrom}:{rfa.region.start}-{rfa.region.stop}:{rfa.region.strand}",
    ]
    if rfa.fragment_strands is not None:
        parts.append(_sha_array(rfa.fragment_strands))
    combined = "|".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def dense_digest(rfa):
    """SHA256 digest of the dense pileup array (fragment_length x position)."""
    dense = rfa.dense_array
    return _sha_array(dense)


def weighted_rfa_digest(rfa):
    """Like rfa_digest but includes weights — for testing the weights path."""
    parts = [
        _sha_array(rfa.starts_0),
        _sha_array(rfa.stops_0),
        _sha_array(rfa.weights),
        str(rfa.is_flipped),
        str(len(rfa.starts_0)),
    ]
    combined = "|".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def select_regions(ctcf_path, n=N_REGIONS, size=REGION_SIZE, seed=RNG_SEED):
    """Select N CTCF regions, expand to `size` bp, from diverse chromosomes.

    Returns a list of (chrom, start, stop) tuples.  The regions are centred
    on the original CTCF site and expanded symmetrically.
    """
    rng = np.random.RandomState(seed)
    raw = pd.read_csv(
        ctcf_path, sep="\t", header=None,
        names=["chrom", "start", "stop", "name", "score", "score2", "strand"],
        dtype={"chrom": str},
    )
    autosomes = [f"chr{i}" for i in range(1, 23)]
    raw = raw[raw["chrom"].isin(autosomes)].copy()

    selected = []
    per_chrom = n // 4
    target_chroms = ["chr1", "chr2", "chr5", "chr10"]
    for chrom in target_chroms:
        chrom_rows = raw[raw["chrom"] == chrom]
        if len(chrom_rows) < per_chrom:
            continue
        indices = rng.choice(len(chrom_rows), per_chrom, replace=False)
        for idx in sorted(indices):
            row = chrom_rows.iloc[idx]
            mid = (row["start"] + row["stop"]) // 2
            new_start = max(0, mid - size // 2)
            new_stop = new_start + size
            selected.append((row["chrom"], int(new_start), int(new_stop)))

    return selected


def _digest_file(path):
    h = hashlib.sha256()
    file_size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            file_size += len(chunk)
    return file_size, h.hexdigest()[:16]


def input_provenance():
    rows = []
    for name, path in [("h5", H5_PATH), ("ctcf_source", CTCF_SRC)]:
        file_size, digest = _digest_file(path)
        rows.append({
            "op": "input", "dataset": name, "n": file_size,
            "sha256_16": digest, "status": "correct", "note": str(path),
        })
    return rows


def capture():
    """Run all orientation checks and return manifest rows."""
    from fragments_h5 import FragmentsH5

    rows = []

    def record(op, dataset, n, digest, note="", status="correct"):
        rows.append({
            "op": op, "dataset": dataset, "n": n,
            "sha256_16": digest, "status": status, "note": note,
        })
        print(f"  {op:40} {dataset:30} n={n:<10} {digest} [{status}]")

    regions = select_regions(CTCF_SRC)
    print(f"Selected {len(regions)} regions")

    h5 = FragmentsH5(str(H5_PATH), cache_pointers=False)

    # ── Per-region orientation facts ─────────────────────────────────
    for i, (chrom, start, stop) in enumerate(regions):
        region_name = f"region_{i:02d}"

        for strand_label, strand_val in [("plus", "+"), ("minus", "-"), ("strandless", ".")]:
            region = Region(chrom, start, stop, strand_val, ref="hg38")
            rfa = RegionFragmentArray.from_fragments_h5(h5, region)

            load_status = "correct"
            record(
                f"load_{strand_label}", region_name, len(rfa.starts_0),
                rfa_digest(rfa),
                note=f"{chrom}:{start}-{stop} strand={strand_val} flipped={rfa.is_flipped}",
                status=load_status,
            )
            record(
                f"dense_{strand_label}", region_name, rfa.dense_array.size,
                dense_digest(rfa),
                note=f"dense_array shape={rfa.dense_array.shape}",
            )

        # ── No-autoflip invariant ────────────────────────────────────
        # After removing construction-time autoflip, loading minus must
        # produce the same array data as loading strandless (both unflipped).
        region_sl = Region(chrom, start, stop, ".", ref="hg38")
        rfa_sl = RegionFragmentArray.from_fragments_h5(h5, region_sl)

        region_minus = Region(chrom, start, stop, "-", ref="hg38")
        rfa_minus = RegionFragmentArray.from_fragments_h5(h5, region_minus)

        starts_match = np.array_equal(rfa_sl.starts_0, rfa_minus.starts_0)
        stops_match = np.array_equal(rfa_sl.stops_0, rfa_minus.stops_0)
        both_unflipped = (not rfa_sl.is_flipped) and (not rfa_minus.is_flipped)
        symmetry_ok = starts_match and stops_match and both_unflipped

        sym_digest = _sha_str(
            f"starts={starts_match}|stops={stops_match}|"
            f"unflipped={both_unflipped}"
        )
        sym_status = "correct" if symmetry_ok else "broken:no_autoflip_violated"
        record(
            "symmetry_reverse_strandless_vs_minus", region_name,
            1 if symmetry_ok else 0, sym_digest,
            note=f"starts={starts_match} stops={stops_match} unflipped={both_unflipped}",
            status=sym_status,
        )

    # ── SRDF coupling: resize_regions ────────────────────────────────
    print("\n  SRDF coupling tests...")
    srdf_regions = regions[:10]
    rdf_data = {
        "contig": [r[0] for r in srdf_regions],
        "start": [r[1] for r in srdf_regions],
        "stop": [r[2] for r in srdf_regions],
        "strand": ["-" if i % 2 else "+" for i in range(len(srdf_regions))],
        "sample_id": ["test_sample"] * len(srdf_regions),
        "frag_h5": [h5] * len(srdf_regions),
    }
    srdf = SampleAndRegionDataFrame(pd.DataFrame(rdf_data), ref="hg38")
    srdf = srdf.attach_fragment_arrays(n_workers=1, verbose=0)

    for i, (_, row) in enumerate(srdf.iterrows()):
        rfa = row.fragment_array
        attach_status = "correct"
        record(
            "srdf_attach", f"srdf_region_{i:02d}", len(rfa.starts_0),
            rfa_digest(rfa),
            note=f"strand={row.strand} flipped={rfa.is_flipped}",
            status=attach_status,
        )

    # Resize (shrink to 1024)
    srdf_resized = srdf.resize_regions(1024)
    for i, (_, row) in enumerate(srdf_resized.iterrows()):
        rfa = row.fragment_array
        resize_status = "correct"
        record(
            "srdf_resize_1024", f"srdf_region_{i:02d}", len(rfa.starts_0),
            rfa_digest(rfa),
            note=f"strand={row.strand} flipped={rfa.is_flipped} region={row.contig}:{row.start}-{row.stop}",
            status=resize_status,
        )

    # Bin into windows (512bp), centre-trimmed to a multiple of 512 first.
    # This replaces the deleted mode="valid" but is not identical to it: the
    # trim is strand-aware (owner ruling D14). Rows here are 2048 bp, so the
    # trim is a no-op.
    srdf_binned = srdf.resize_regions(
        512 * (srdf.region_lengths // 512)
    ).bin_regions_into_windows(512)
    for i, (_, row) in enumerate(srdf_binned.iterrows()):
        rfa = row.fragment_array
        bin_status = "correct"
        record(
            "srdf_bin_512", f"srdf_window_{i:02d}", len(rfa.starts_0),
            rfa_digest(rfa),
            note=f"strand={row.strand} flipped={rfa.is_flipped} region={row.contig}:{row.start}-{row.stop}",
            status=bin_status,
        )

    # ── Non-default index ────────────────────────────────────────────
    print("\n  Non-default index test...")
    srdf_reindexed = srdf.copy()
    srdf_reindexed.index = pd.RangeIndex(100, 100 + len(srdf_reindexed))
    srdf_reindexed_resized = srdf_reindexed.resize_regions(1024)
    for i, (idx, row) in enumerate(srdf_reindexed_resized.iterrows()):
        rfa = row.fragment_array
        reindex_status = "correct"
        record(
            "srdf_reindex_resize", f"srdf_region_{i:02d}", len(rfa.starts_0),
            rfa_digest(rfa),
            note=f"index={idx} strand={row.strand} flipped={rfa.is_flipped}",
            status=reindex_status,
        )

    # ── Weights callback path ───────────────────────────────────────
    # Defect 2: generate_weights_callback returns weights in original
    # genomic order; the minus-strand block of from_fragments_h5 does NOT
    # reverse them, while reverse_strand() does (line 759).  A position-
    # dependent callback makes the reversal observable.
    print("\n  Weights callback test...")

    def _position_weights(starts, stops, supp_data):
        if len(starts) == 0:
            return np.array([], dtype=np.float64)
        mids = (starts.astype(np.float64) + stops.astype(np.float64)) / 2.0
        span = mids.max() - mids.min()
        if span == 0:
            return np.ones(len(starts), dtype=np.float64)
        return 1.0 + (mids - mids.min()) / span

    weight_regions = regions[:5]
    for i, (chrom, start, stop) in enumerate(weight_regions):
        region_name = f"wt_region_{i:02d}"

        for strand_label, strand_val in [("plus", "+"), ("minus", "-"), ("strandless", ".")]:
            region = Region(chrom, start, stop, strand_val, ref="hg38")
            rfa = RegionFragmentArray.from_fragments_h5(
                h5, region, generate_weights_callback=_position_weights,
            )

            wt_status = "correct"
            record(
                f"weighted_load_{strand_label}", region_name,
                len(rfa.starts_0), weighted_rfa_digest(rfa),
                note=f"{chrom}:{start}-{stop} strand={strand_val}",
                status=wt_status,
            )

        # Weights no-autoflip: minus and strandless loads produce same weights
        region_sl = Region(chrom, start, stop, ".", ref="hg38")
        rfa_sl = RegionFragmentArray.from_fragments_h5(
            h5, region_sl, generate_weights_callback=_position_weights,
        )

        region_minus = Region(chrom, start, stop, "-", ref="hg38")
        rfa_minus = RegionFragmentArray.from_fragments_h5(
            h5, region_minus, generate_weights_callback=_position_weights,
        )

        weights_match = np.array_equal(rfa_sl.weights, rfa_minus.weights)
        starts_match = np.array_equal(rfa_sl.starts_0, rfa_minus.starts_0)
        wt_sym_ok = weights_match and starts_match
        wt_sym_digest = _sha_str(
            f"weights={weights_match}|starts={starts_match}"
        )
        record(
            "symmetry_weights_strandless_vs_minus", region_name,
            1 if wt_sym_ok else 0, wt_sym_digest,
            note=f"weights={weights_match} starts={starts_match}",
            status="correct" if wt_sym_ok else "broken:weights_mismatch",
        )

    h5.close()
    return pd.DataFrame(rows)


# ── Frozen SRDF differential reference (Phase 4a-i, F3) ──────────────────
#
# The live differential in test_orientation_real_data.py compares the hook
# path against the SRDF overrides at one commit. 4a-ii deletes the overrides,
# so that comparison cannot outlive them. This section freezes the override
# output as DATA: every transform the differential runs, on every dataset it
# runs them on, digesting every RegionFragmentArray.__init__ field. 4a-ii is
# then checked against the manifest, not against code that no longer exists.
#
# The datasets, the ops and the field list live here, and the test imports
# them, so the frozen artifact and the live test cannot drift apart.

SRDF_N_REGIONS = 10
SRDF_DATASETS = ("plain", "weighted", "reindexed", "oriented", "hg19")


def position_weights(starts, stops, supp_data):
    """Position-dependent weights, so a reversal or a mis-trim is visible."""
    if len(starts) == 0:
        return np.array([], dtype=np.float64)
    mids = (starts.astype(np.float64) + stops.astype(np.float64)) / 2.0
    span = mids.max() - mids.min()
    if span == 0:
        return np.ones(len(starts), dtype=np.float64)
    return 1.0 + (mids - mids.min()) / span


# (label, override call, free-function call). Every transform shrinks;
# widening is refused by the overrides and is 4a-ii's refusal problem.
SRDF_OPS = [
    ("resize_1024",
     lambda s: s.resize_regions(1024),
     lambda g, s: g.resize_regions(s, 1024)),
    # Per-row sizes; an ndarray, though a plain list is accepted too.
    ("resize_per_row",
     lambda s: s.resize_regions(np.arange(600, 600 + 37 * len(s), 37)),
     lambda g, s: g.resize_regions(s, np.arange(600, 600 + 37 * len(s), 37))),
    # The *_valid labels are kept so the frozen rows stay keyed: they were
    # captured with the deleted mode="valid", which centre-trimmed each row
    # to a stride multiple. Every manifest region is REGION_SIZE = 2048 bp,
    # a multiple of 512 and 128, so the resize below is an exact no-op on
    # every row. These rows therefore pin the exact-bin path and the
    # fragment-array coupling on already-fitting rows; they prove NOTHING
    # about the trim. resize_regions is not identical to the old valid
    # trim in general: it is strand-aware, and writing E for the trimmed
    # length it moves 1 bp exactly when L is even and E odd (strand +/.)
    # or L is odd and E even (strand -); same parity agrees on every
    # strand (owner ruling D14, 2026-12-02). The trim itself is tested in
    # test_region_dataframe_ops.py.
    ("bin_512_valid",
     lambda s: s.resize_regions(512 * (s.region_lengths // 512))
                .bin_regions_into_windows(512),
     lambda g, s: g.bin_regions_into_windows(
         g.resize_regions(s, 512 * (s.region_lengths // 512)), 512)),
    ("bin_512_stride_128_valid",
     lambda s: s.resize_regions(128 * (s.region_lengths // 128))
                .bin_regions_into_windows(512, stride=128),
     lambda g, s: g.bin_regions_into_windows(
         g.resize_regions(s, 128 * (s.region_lengths // 128)), 512, 128)),
    ("bin_256_exact",
     lambda s: s.bin_regions_into_windows(256),
     lambda g, s: g.bin_regions_into_windows(s, 256)),
    ("truncate_100_37",
     lambda s: s.truncate_regions(100, 37),
     lambda g, s: g.truncate_regions(s, 100, 37)),
    ("truncate_strand_aware",
     lambda s: s.truncate_regions(300, 11, strand_aware=True),
     lambda g, s: g.truncate_regions(s, 300, 11, strand_aware=True)),
    ("resize_boundaries_shrink",
     lambda s: s._resize_region_boundaries(left=50, right=-80),
     lambda g, s: g._resize_region_boundaries(s, left=50, right=-80)),
]


def rfa_field_names():
    """Every `RegionFragmentArray.__init__` field, read from the signature.

    Derived rather than listed so a field added to the constructor is
    digested automatically. A hand-kept list once omitted gc and all four
    methylation arrays, and `rfa_digest` above still omits weights, gc and
    methyl -- which is why the SRDF reference uses `rfa_full_digest`.
    """
    import inspect
    params = inspect.signature(RegionFragmentArray.__init__).parameters
    # `validate_data` is a constructor switch, not stored state.
    return [p for p in params if p not in ("self", "validate_data")]


def _field_token(v):
    if v is None:
        return "None"
    if isinstance(v, Region):
        return f"Region({v.chrom}:{v.start}-{v.stop}:{v.strand}:{v.ref})"
    if isinstance(v, (bool, np.bool_)) or np.isscalar(v):
        return f"{type(v).__name__}:{v!r}"
    a = np.ascontiguousarray(np.asarray(v))
    return f"{a.dtype.str}{a.shape}:{_sha_array(a)}"


def rfa_full_digest(rfa):
    """Digest of every constructor field, dtype and shape included, plus
    which optional fields were default-allocated and the dense pileup."""
    parts = [f"{name}={_field_token(getattr(rfa, name))}" for name in rfa_field_names()]
    parts.append(f"_default_fields={sorted(rfa._default_fields)}")
    parts.append(f"dense={_field_token(rfa.dense_array)}")
    return _sha_str("|".join(parts))


def build_differential_srdfs(h5):
    """The differential's datasets, keyed by SRDF_DATASETS.

    `oriented` puts stranded rows through make_data_direction_match_strand,
    so every "-" row is is_flipped=True (strandless rows raise TypeError
    there and are left alone). `hg19` is built and attached under
    ref="hg19": same coordinates, different reference label.
    """
    regions = select_regions(CTCF_SRC)[:SRDF_N_REGIONS]
    frame = pd.DataFrame({
        "contig": [r[0] for r in regions],
        "start": [r[1] for r in regions],
        "stop": [r[2] for r in regions],
        # +, -, . cycle so every strand path is exercised.
        "strand": [("+", "-", ".")[i % 3] for i in range(len(regions))],
        "sample_id": ["test_sample"] * len(regions),
        "frag_h5": [h5] * len(regions),
    })
    plain = SampleAndRegionDataFrame(frame.copy(), ref="hg38")
    plain = plain.attach_fragment_arrays(n_workers=1, verbose=0)
    weighted = SampleAndRegionDataFrame(frame.copy(), ref="hg38")
    weighted = weighted.attach_fragment_arrays(
        n_workers=1, verbose=0, generate_weights_callback=position_weights,
    )
    reindexed = weighted.copy()
    reindexed.index = pd.RangeIndex(100, 100 + len(reindexed))
    oriented = weighted.copy()
    oriented["fragment_array"] = [
        fa.make_data_direction_match_strand() if fa.strand in ("+", "-") else fa
        for fa in weighted["fragment_array"]
    ]
    hg19 = SampleAndRegionDataFrame(frame.copy(), ref="hg19")
    hg19 = hg19.attach_fragment_arrays(
        n_workers=1, verbose=0, generate_weights_callback=position_weights,
    )
    out = {"plain": plain, "weighted": weighted, "reindexed": reindexed,
           "oriented": oriented, "hg19": hg19}
    assert tuple(out) == SRDF_DATASETS
    return out


def run_srdf_path(path, override, free, srdf):
    """Apply one transform by `path` ("override" or "hook"); return the
    resulting frame and its arrays. The hook path is what 4a-ii must do:
    move coordinates with the layer-2 free function, then `on_resize` each
    row onto its new region from `iter_regions` (strand and ref kept)."""
    from fragmentomics_tools import geometry
    if path == "override":
        out = override(srdf.copy())
        return out, list(out["fragment_array"])
    if path == "hook":
        moved = free(geometry, srdf.copy())
        return moved, [
            fa.on_resize(region)
            for region, fa in zip(moved.iter_regions(), moved["fragment_array"])
        ]
    raise ValueError(f"unknown path {path!r}")


def srdf_rows(path, label, override, free, dataset, srdf):
    """Manifest rows for one (path, transform, dataset).

    A refusal is recorded as ONE row with status="refused", n=0 and a digest
    of the exception type and first message line -- never as fragment data.
    """
    op = f"srdf_{label}"
    try:
        frame, arrays = run_srdf_path(path, override, free, srdf)
    except ValueError as e:
        msg = str(e).splitlines()[0]
        return [{
            "op": op, "dataset": f"{dataset}/refused", "n": 0,
            # The message is digested too: a different refusal must not match.
            "sha256_16": _sha_str(f"{type(e).__name__}: {msg}"), "status": "refused",
            "note": f"{type(e).__name__}: {msg[:120]}",
        }]
    rows = []
    for i, ((idx, row), fa) in enumerate(zip(frame.iterrows(), arrays)):
        rows.append({
            "op": op, "dataset": f"{dataset}/row_{i:03d}",
            "n": len(fa.starts_0),
            # Row identity is digested with the array, so a frame/array
            # misalignment or a wrong index moves the digest.
            "sha256_16": _sha_str(
                f"{idx}|{row.contig}:{row.start}-{row.stop}:{row.strand}"
                f"|{rfa_full_digest(fa)}"
            ),
            "status": "correct",
            "note": (f"index={idx} {row.contig}:{row.start}-{row.stop}:{row.strand}"
                     f" flipped={fa.is_flipped}"),
        })
    return rows


def capture_srdf_differential(path="override"):
    """All SRDF differential rows by one path. The committed manifest is
    captured from the override path, the reference while it still runs."""
    from fragments_h5 import FragmentsH5
    h5 = FragmentsH5(str(H5_PATH), cache_pointers=False)
    try:
        srdfs = build_differential_srdfs(h5)
        names = rfa_field_names()
        rows = [{
            "op": "fields", "dataset": "RegionFragmentArray.__init__",
            "n": len(names), "sha256_16": _sha_str(",".join(names)),
            "status": "correct", "note": ",".join(names),
        }]
        for label, override, free in SRDF_OPS:
            for dataset in SRDF_DATASETS:
                rows += srdf_rows(path, label, override, free, dataset, srdfs[dataset])
    finally:
        h5.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Capture orientation fixtures on real data."
    )
    ap.add_argument(
        "--out", default=None,
        help="manifest output path (default: print to stdout only)",
    )
    ap.add_argument(
        "--srdf-out", default=None,
        help="SRDF differential manifest output path (override path only)",
    )
    args = ap.parse_args()

    if args.srdf_out:
        srdf = pd.concat(
            [pd.DataFrame(input_provenance()), capture_srdf_differential("override")],
            ignore_index=True,
        )
        out_path = Path(args.srdf_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        srdf.to_csv(str(out_path), sep="\t", index=False)
        print(f"Wrote {args.srdf_out} ({len(srdf)} rows)")
        return 0

    print("Input provenance:")
    provenance = input_provenance()
    for r in provenance:
        print(f"  {r['dataset']:15} {r['n']:>12} bytes  {r['sha256_16']}")
    print()

    print("Capturing:")
    manifest = pd.concat(
        [pd.DataFrame(provenance), capture()], ignore_index=True
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(str(out_path), sep="\t", index=False)
        print(f"\nWrote {args.out} ({len(manifest)} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
