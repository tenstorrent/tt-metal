# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

from ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter import (  # noqa: F401
    EXCLUSIONS,
    INPUT_TAGGERS,
    PROPERTIES,
    SUPPORTED,
    call_axes,
    check_axes,
    default_compute_kernel_config,
    matmul_reduce_scatter,
    validate,
)
