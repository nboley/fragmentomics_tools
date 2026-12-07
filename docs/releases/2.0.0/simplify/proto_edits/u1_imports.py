"""U1: unused imports, duplicate imports, dead private helper, and the stray
string expression / commented-out import blocks at module top.
dataframe.py, region.py, fragment_array.py. No name any caller imports is
removed (callers/imports.txt: AST scan of FT @b3ece21 and biomarker-projects)."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1]) / "fragmentomics_tools"

EDITS = {
"dataframe.py": [
("""import os
import copy
import logging
import warnings
from collections import defaultdict
from functools import reduce
from itertools import chain
from typing import Dict, List, Union, Optional, Sequence, Iterable, Tuple
from zlib import crc32
import pandas.core.internals""", """import os
import logging
import warnings
from itertools import chain
from typing import List, Union, Optional, Sequence, Iterable
import pandas.core.internals"""),
("""from tqdm.contrib.concurrent import process_map
from tqdm import tqdm

tqdm.pandas()
from joblib import delayed, Parallel

import multiprocessing
import threading
import pickle
from concurrent.futures import ProcessPoolExecutor
import traceback

# from tqdm.contrib.concurrent import process_map
# from p_tqdm import p_map


import pysam
import logging

from fragments_h5 import FragmentsH5

from fragmentomics_tools.region import Region, OutOfBoundsError
from fragmentomics_tools.formats import BedReader, BigWigReader
# Pfm import deferred to avoid top-level torch dependency (see motif.py)
# from fragmentomics_tools.motif import Pfm
from fragmentomics_tools.util.liftover import RegionLiftOver

# from fbio.formats import BedReader, BigWigReader
# from fbio.fragments_h5 import FragmentsH5
# from fbio.liftover import RegionLiftOver
# from fbio.region import Region, OutOfBoundsError
# from fbio.util import aws_utils
# from fbio.util.iter_utils import windowed_range
# from fbio.util.misc_utils import progress_bar
# from ravel.util.ml_utils import get_indices_of_balanced_labels


logger = logging.getLogger(__name__)



# RegionFragmentArray, FragmentArray, merge_fragment_arrays are imported lazily
# inside the methods that need them, to avoid pulling numba (0.80s) at import
# time.  See docs/architecture/interval_api_design.md §import-graph.
""", """from tqdm import tqdm

tqdm.pandas()

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor

import pysam

from fragments_h5 import FragmentsH5

from fragmentomics_tools.region import Region
from fragmentomics_tools.formats import BedReader
from fragmentomics_tools.util.liftover import RegionLiftOver


logger = logging.getLogger(__name__)

# The fragment-array stack and motif.Pfm are imported inside the methods
# that use them: numba (0.80s) and torch stay off the import path.
"""),
("""        )



def _bytes_to_float(b):
    return float(crc32(b) & 0xFFFFFFFF) / 2**32


class DataFrameBase""", """        )


class DataFrameBase"""),
],
"region.py": [
("""import os
import re
from dataclasses import dataclass, fields
from enum import Enum
from typing import List, Optional, Sequence, Union
""", """import re
from dataclasses import dataclass, fields
from enum import Enum
from typing import List, Optional
"""),
("""from fragmentomics_tools.contig import (
    CONTIG_LENGTHS,
    CONTIGS,
    STANDARD_CHROMS,
    get_reference_path,
)

from sequence import one_hot_encode_sequences

\"\"\"
from fbio.util.dataclass_utils import DataClassMixin
from fbio.util.misc_utils import cmp
from pyDNAbinding.sequence import one_hot_encode_sequences
\"\"\"
""", """from fragmentomics_tools.contig import CONTIG_LENGTHS, CONTIGS, STANDARD_CHROMS

# Re-exported: ten modules import one_hot_encode_sequences from here.
from sequence import one_hot_encode_sequences
"""),
],
"fragment_array/fragment_array.py": [
("""import functools
import logging
""", """import logging
"""),
("""import sparse
import scipy
from scipy.sparse import coo_matrix""", """import sparse
from scipy.sparse import coo_matrix"""),
("""from .fragment_matrix import RegionFragmentMatrix, FragmentMatrix
from .fragment_matrix_math import reverse_sum_pool
""", """from .fragment_matrix import RegionFragmentMatrix, FragmentMatrix
"""),
("""DEFAULT_MAX_SCALING_FACTOR: float = 10.0


import numpy

@numba.njit""", """DEFAULT_MAX_SCALING_FACTOR: float = 10.0


@numba.njit"""),
],
}
for name, reps in EDITS.items():
    p = root / name
    s = p.read_text()
    for a, b in reps:
        assert s.count(a) == 1, (name, a[:70])
        s = s.replace(a, b)
    p.write_text(s)
print("u1 ok")
