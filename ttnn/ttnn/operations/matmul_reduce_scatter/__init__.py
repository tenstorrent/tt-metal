# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused matmul + SUM reduce-scatter over one mesh axis, as one ttnn.generic_op.

    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
"""

from .matmul_reduce_scatter import (  # noqa: F401
    EXCLUSIONS,
    INPUT_TAGGERS,
    SUPPORTED,
    default_compute_kernel_config,
    matmul_reduce_scatter,
    validate,
)

__all__ = ["matmul_reduce_scatter", "INPUT_TAGGERS", "SUPPORTED", "EXCLUSIONS", "validate"]
