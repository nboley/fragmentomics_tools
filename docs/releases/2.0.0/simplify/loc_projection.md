# LOC projection — fragmentomics_tools 2.0.0 simplification

**Answer.** [Verified] The 3,431 target is reachable **without** the owner-gated API removals:
the behaviour-preserving plan measures **3,359** code lines on `fa5b450`, 72 under target.
With the owner's Group A removals it is ≈3,124; with Groups A+B ≈2,970 [Inferred].

Counting rules: `/efs/analytics/nathanboley/em_evidence/version_2/loc/loc.py` (`counts()`;
docstrings and `#` lines are prose, blank lines ignored). Script: `loc_cmp.py`.
"Plan" columns are **measured** on a real prototype tree (`replay_fa5b450/`, built by
`replay.py head_fa5b450 replay_fa5b450` from `git archive fa5b450`), not estimated.

## Per file: code

| file | main | HEAD `fa5b450` | plan (U1–U7, P1, P2) | + U5b | + group A [Inferred] | + group B [Inferred] |
|---|---:|---:|---:|---:|---:|---:|
| dataframe.py | 1,543 | 1,012 | **892** | 892 | ≈823 | ≈730 |
| geometry.py | 0 | 357 | **355** | 344 | 344 | 344 |
| intervals.py | 0 | 277 | **265** | 265 | 265 | 265 |
| annotation.py | 0 | 21 | **21** | 21 | 21 | 21 |
| fldist.py | 0 | 54 | **54** | 54 | 54 | 54 |
| region.py | 522 | 518 | **503** | 503 | ≈454 | ≈438 |
| fragment_array/fragment_array.py | 1,366 | 1,413 | **1,269** | 1,269 | ≈1,163 | ≈1,118 |
| **TOTAL** | **3,431** | **3,652** | **3,359** | **3,348** | **≈3,124** | **≈2,970** |

## Per file: prose

| file | main | HEAD `fa5b450` | plan | + U5b | + group A [Inferred] | + group B [Inferred] |
|---|---:|---:|---:|---:|---:|---:|
| dataframe.py | 609 | 459 | **355** | 355 | ≈336 | ≈323 |
| geometry.py | 0 | 146 | **116** | 116 | 116 | 116 |
| intervals.py | 0 | 225 | **154** | 154 | 154 | 154 |
| annotation.py | 0 | 43 | **31** | 31 | 31 | 31 |
| fldist.py | 0 | 1 | **1** | 1 | 1 | 1 |
| region.py | 309 | 322 | **311** | 311 | ≈270 | ≈269 |
| fragment_array/fragment_array.py | 417 | 459 | **433** | 433 | ≈410 | ≈404 |
| **TOTAL** | **1,335** | **1,655** | **1,401** | **1,401** | **≈1,318** | **≈1,298** |

## Per unit (measured, on `fa5b450`)

| unit | code | prose | running code | running prose |
|---|---:|---:|---:|---:|
| HEAD `fa5b450` | | | 3,652 | 1,655 |
| U1 imports / module-top dead text | −26 | −12 | 3,626 | 1,643 |
| U2 dead code | −23 | −5 | 3,603 | 1,638 |
| U3 geometry methods = layer-2 functions | −52 | +2 | 3,551 | 1,640 |
| U4 dataframe duplication | −56 | −33 | 3,495 | 1,607 |
| U5 `_shift_boundaries` | −2 | 0 | 3,493 | 1,607 |
| U6 intervals | −12 | 0 | 3,481 | 1,607 |
| U7 fragment_array concat / eq / str | −121 | −7 | 3,360 | 1,600 |
| P1 prose, layer 2 | 0 | −113 | 3,360 | 1,487 |
| P2 prose, core | −1 | −86 | **3,359** | **1,401** |
| U5b (owner nod) | −11 | 0 | 3,348 | 1,401 |

The same scripts on the earlier base `b3ece21` give the same per-unit deltas
(3,644 → 3,351). The fix-round commits `7707da5`/`a73cb81` add 8 code / 6 prose and do not
conflict with any unit [Verified: `replay.py` on both bases].

## Reachability

- **Code, without owner removals: YES.** [Verified] 3,359 ≤ 3,431, 72 lines of headroom.
  The headroom absorbs future fix-round growth of that size. U7 alone (−121) is the largest
  single contributor; without U7 the plan reaches 3,480, which misses the target.
- **Code, with owner removals:** ≈3,124 (A) or ≈2,970 (A+B), which is 9–13% below `main` [Inferred:
  symbol line spans in the prototype, `callers/symbol_lines.py`; freed imports such as
  `trimmed_std`/`sparse` would add 1–3 more lines of saving].
- **Prose: reduced −254 (−15%) but still 66 lines above `main`** without removals [Verified].
  Group A brings it to ≈1,318, below `main`'s 1,335 [Inferred]. Most of Group A's prose is
  the fbio-dependent Region doctests (38 lines), which are the suite's 3 skipped tests.
- **What the 7-file metric does not see.** `CHANGELOG.md`, `docs/` and `CLAUDE.md` are outside
  the count. P1 moves the old-`mode="valid"` parity rule out of a docstring; `CHANGELOG.md` B13 already
  holds it, so nothing is lost.
