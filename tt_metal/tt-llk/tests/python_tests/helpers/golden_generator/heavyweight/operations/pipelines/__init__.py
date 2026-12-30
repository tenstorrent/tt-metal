# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""One module per operation: the pipelines themselves.

Each declares a chain of data-transfer blocks and supplies the arithmetic
between them. The machinery is one level up, and so are the architectures,
since an operation takes one as an argument. See :mod:`..arch`.
"""

from .datacopy import DataCopyGolden
from .eltwise import EltwiseBinaryGolden
from .matmul import MatmulGolden
from .mul_reduce_scalar import MulReduceScalarGolden
from .reduce import ReduceGolden
from .reuse_dest import EltwiseBinaryReuseDestGolden
from .sfpu import SfpuGolden

__all__ = [
    "DataCopyGolden",
    "EltwiseBinaryGolden",
    "EltwiseBinaryReuseDestGolden",
    "MatmulGolden",
    "MulReduceScalarGolden",
    "ReduceGolden",
    "SfpuGolden",
]
