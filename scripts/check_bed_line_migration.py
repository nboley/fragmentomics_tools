"""Check the BED3/BED6 one-liners in CHANGELOG.md against the removed methods.

Extracts the ``BED3:`` and ``BED6:`` code spans verbatim from CHANGELOG.md,
runs them on a RegionDataFrame, and compares the written lines with
``Region.to_bed3_line`` / ``to_bed6_line`` taken from the last commit that
had them. Exits nonzero on any difference.

Run from the repo root: ``python scripts/check_bed_line_migration.py``.
Needs a clone that has the ``v1.5.0`` tag.
"""

import ast
import os
import re
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pandas as pd  # noqa: E402

from fragmentomics_tools.dataframe import RegionDataFrame  # noqa: E402
from fragmentomics_tools.region import Region  # noqa: E402

# Last release with to_bed3_line / to_bed6_line / bed_strand.
OLD_REV = "v1.5.0"
OLD_METHODS = ("to_bed3_line", "bed_strand", "to_bed6_line")


def old_bed_methods():
    """Return a class carrying the removed methods, compiled from OLD_REV."""
    src = subprocess.run(
        ["git", "-C", REPO_ROOT, "show", f"{OLD_REV}:fragmentomics_tools/region.py"],
        check=True, capture_output=True, text=True,
    ).stdout
    region_cls = next(
        node for node in ast.parse(src).body
        if isinstance(node, ast.ClassDef) and node.name == "Region"
    )
    methods = [
        node for node in region_cls.body
        if isinstance(node, ast.FunctionDef) and node.name in OLD_METHODS
    ]
    assert sorted(m.name for m in methods) == sorted(OLD_METHODS), methods
    module = ast.Module(
        body=[ast.ClassDef(name="OldBed", bases=[], keywords=[], body=methods,
                           decorator_list=[])],
        type_ignores=[],
    )
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), OLD_REV, "exec"), namespace)
    return namespace["OldBed"]


def changelog_one_liners():
    with open(os.path.join(REPO_ROOT, "CHANGELOG.md")) as fp:
        text = fp.read()
    found = dict(re.findall(r"^  - (BED[36]): `(.+)`$", text, flags=re.M))
    assert set(found) == {"BED3", "BED6"}, found
    return found


def main():
    OldBed = old_bed_methods()
    regions = [
        Region("chr1", 10, 20, strand="+"),
        Region("chr2", 5, 9, strand="-"),
        Region("chr3", 0, 4, strand="."),
        Region("chr4", 100, 150),
    ]
    old = {"BED3": [], "BED6": []}
    for reg in regions:
        shim = OldBed()
        shim.chrom, shim.start, shim.stop, shim.strand = (
            reg.chrom, reg.start, reg.stop, reg.strand)
        old["BED3"].append(shim.to_bed3_line())
        old["BED6"].append(shim.to_bed6_line())

    rdf = RegionDataFrame.from_regions(regions, ref="hg38")
    failed = False
    for kind, code in sorted(changelog_one_liners().items()):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.bed")
            print(f"{kind} code: {code}")
            exec(code, {"pd": pd, "rdf": rdf, "path": path})
            with open(path) as fp:
                new_lines = fp.read().splitlines()
        same = new_lines == old[kind]
        failed |= not same
        for o, n in zip(old[kind], new_lines):
            print(f"  old {o!r}\n  new {n!r}")
        print(f"{kind}: {'IDENTICAL' if same else 'DIFFERENT'} "
              f"({len(old[kind])} old lines, {len(new_lines)} new lines)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
