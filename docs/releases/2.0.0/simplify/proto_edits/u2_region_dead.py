"""U2 (region.py): the first `shift` definition (the second one, later in the
class body, is the live one) and a no-op `if ...: pass` block in __post_init__.

NOT included: five_prime_shift/three_prime_shift `else: assert False`. That
branch is LIVE for strandless regions, because `if not self.strand_is_set:`
never calls the method. diff_probe caught it (region.5p.None)."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/region.py"
s = p.read_text()
reps = [
("""    def shift(self, offset: int = 0):
        return self.replace(start=self.start + offset, stop=self.stop + offset)

    def left_shift""", """    def left_shift"""),
("""        if self.ref != 'NA' and self.chrom != "NA" and self.chrom not in CONTIG_LENGTHS[self.ref]:
            pass
            #raise ValueError(f"{self.chrom} not found in CONTIG_LENGTHS for {self.ref}")

        assert""", """        assert"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
p.write_text(s)
print("u2_region ok")
