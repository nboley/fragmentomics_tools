"""U3 (dataframe.py): the seven geometry methods become direct references to
the layer-2 free functions. `from fragmentomics_tools import geometry` is added
to the module imports by U1's header rewrite (counted there: +1 line)."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/dataframe.py"
s = p.read_text()
reps = [
("""    @property
    def region_lengths(self):
        from fragmentomics_tools.geometry import region_lengths
        return region_lengths(self)

    def center_on_summit(self):
        from fragmentomics_tools.geometry import center_on_summit
        return center_on_summit(self)

""", """    # Geometry is layer 2 (geometry.py). Each method IS the free function,
    # so the method and the free form cannot drift apart.
    region_lengths = property(geometry.region_lengths)
    center_on_summit = geometry.center_on_summit
    _resize_region_boundaries = geometry._resize_region_boundaries
    expand_regions = geometry.expand_regions
    truncate_regions = geometry.truncate_regions
    resize_regions = geometry.resize_regions
    bin_regions_into_windows = geometry.bin_regions_into_windows

"""),
("""    def _resize_region_boundaries(
        self,
        left: int = 0,
        right: int = 0,
        strand_aware: bool = False,
        discard_invalid_resizes: bool = False,
    ):
        from fragmentomics_tools.geometry import _resize_region_boundaries
        return _resize_region_boundaries(
            self, left, right, strand_aware,
            discard_invalid_resizes,
        )

    def expand_regions(
        self,
        /,
        left_amt: int = 0,
        right_amt: int = 0,
        strand_aware: bool = False,
        discard_invalid_resizes: bool = False,
    ):
        from fragmentomics_tools.geometry import expand_regions
        return expand_regions(
            self, left_amt, right_amt, strand_aware, discard_invalid_resizes,
        )

    def truncate_regions(
        self,
        /,
        left_amt: int = 0,
        right_amt: int = 0,
        strand_aware: bool = False,
        discard_invalid_resizes: bool = False,
    ):
        from fragmentomics_tools.geometry import truncate_regions
        return truncate_regions(
            self, left_amt, right_amt, strand_aware, discard_invalid_resizes,
        )

    def resize_regions(
        self,
        new_size: Union[int, Sequence[int]],
        discard_invalid_resizes: bool = False,
        discard_buffer_bp: int = 0,
    ):
        from fragmentomics_tools.geometry import resize_regions
        return resize_regions(
            self, new_size, discard_invalid_resizes,
            discard_buffer_bp,
        )

    def bin_regions_into_windows(self, window_size, stride=None):
        from fragmentomics_tools.geometry import bin_regions_into_windows
        return bin_regions_into_windows(self, window_size, stride)

""", ""),
("""        from fragmentomics_tools.geometry import (
            _apply_geometry,
            _positional_columns,
        )

        with torch.no_grad():
            # The search window""", """        from fragmentomics_tools.geometry import _apply_geometry, _positional_columns

        with torch.no_grad():
            # The search window"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
s = s.replace("from fragmentomics_tools.region import Region\n",
              "from fragmentomics_tools import geometry\nfrom fragmentomics_tools.region import Region\n", 1)
s = s.replace("from typing import List, Union, Optional, Sequence, Iterable\n",
              "from typing import List, Union, Optional, Iterable\n")
p.write_text(s)
print("u3 ok")
