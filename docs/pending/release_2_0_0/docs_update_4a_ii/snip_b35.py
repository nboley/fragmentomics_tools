import pandas as pd
from fragmentomics_tools.dataframe import SampleAndRegionDataFrame

df = pd.DataFrame(dict(contig=["chr1"], start=[0], stop=[100], strand=["+"],
                        sample_id=["s1"], frag_h5=["unused.h5"]))
srdf = SampleAndRegionDataFrame(df, ref="hg38")
assert not srdf.has_fragment_array

try:
    srdf.set_fragment_array_weights(lambda fa: fa)
    raise AssertionError("expected ValueError")
except ValueError as e:
    assert "attach_fragment_arrays" in str(e), str(e)
    print("ValueError OK, message names attach_fragment_arrays:", str(e))
except AssertionError:
    print("FAIL: assert was stripped under -O" if __debug__ is False else "FAIL: raised AssertionError, not ValueError")
    raise

print("checking python -O does not strip it...")
