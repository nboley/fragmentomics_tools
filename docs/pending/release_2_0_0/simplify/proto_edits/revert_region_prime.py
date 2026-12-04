"""Revert U2's five/three_prime_shift edit: the `else: assert False` branch is
LIVE for strandless regions because `if not self.strand_is_set:` never calls
the method (a bound method is truthy). Found by diff_probe region.5p.None."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/region.py"
s = p.read_text()
for a, b in [
("""        if self.strand == "+":
            return self.left_shift(offset)
        return self.right_shift(-offset)""", """        if self.strand == "+":
            return self.left_shift(offset)
        elif self.strand == "-":
            return self.right_shift(-offset)
        else:
            assert (
                False
            ), "Unreachable -- this should be caught by checking that strand is set\""""),
("""        if self.strand == "+":
            return self.right_shift(offset)
        return self.left_shift(-offset)""", """        if self.strand == "+":
            return self.right_shift(offset)
        elif self.strand == "-":
            return self.left_shift(-offset)
        else:
            assert (
                False
            ), "Unreachable -- this should be caught by checking that strand is set\""""),
]:
    assert s.count(a) == 1; s = s.replace(a, b)
p.write_text(s); print("reverted")
