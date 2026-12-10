# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

from .matmul_reduce_scatter import (  # noqa: F401
    EXCLUSIONS,
    INPUT_TAGGERS,
    default_compute_kernel_config,
    SUPPORTED,
    matmul_reduce_scatter,
    validate,
)
