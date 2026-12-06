"""U2 (fragment_array.py): unreachable branches and dead statements."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/fragment_array/fragment_array.py"
s = p.read_text()
reps = [
("""        if return_sparse:
            return x
        else:
            return x.todense()
        pass
""", """        if return_sparse:
            return x
        else:
            return x.todense()
"""),
("""    density_ends = density_stops - 1

    # filter out of bounds starts/ends
    t = pandas.DataFrame(
        dict(
            density_starts=density_starts,
            density_ends=density_ends,
            density_vals=density_vals,
        )
    )
    t = t.query(f"0 <= density_starts < {length} and 0 <= density_ends <= {length}")

""", """    density_ends = density_stops - 1

"""),
("""                if k == "region":
                    print(val.tobytes().decode("utf-8"))
                    data: Region = Region.from_region_str(val.tobytes().decode("utf-8"))
                elif k == "max_frag_len":
                    data = val
                else:
                    data = val
""", """                if k == "region":
                    print(val.tobytes().decode("utf-8"))
                    data: Region = Region.from_region_str(val.tobytes().decode("utf-8"))
                else:
                    data = val
"""),
("""        if self.strand == "+":
            return self.left_resize(new_length)
        elif self.strand == "-":
            return self.right_resize(new_length)
        else:
            assert False, "Unreachable -- should be caught by the region resize"
""", """        if self.strand == "+":
            return self.left_resize(new_length)
        return self.right_resize(new_length)
"""),
("""        if self.strand == "+":
            return self.right_resize(new_length)
        elif self.strand == "-":
            return self.left_resize(new_length)
        else:
            assert False, "Unreachable -- should be caught by the region resize"
""", """        if self.strand == "+":
            return self.right_resize(new_length)
        return self.left_resize(new_length)
"""),
("""        if left_amt > 0:
            assert left_amt >= 0
            return self.shift_and_zero_pad(left_amt)._shift_boundaries(left=-left_amt)
        elif right_amt > 0:
            assert right_amt >= 0
            return""", """        if left_amt > 0:
            return self.shift_and_zero_pad(left_amt)._shift_boundaries(left=-left_amt)
        elif right_amt > 0:
            return"""),
("""    # def truncate(self, /, left_amt=0, right_amt=0):
    #    # self = self._replace(region=self.region.truncate(left_amt=left_amt, right_amt=right_amt))
    #    return super().truncate(left_amt=left_amt, right_amt=right_amt)

""", ""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
p.write_text(s)
print("u2_fa_dead ok")
