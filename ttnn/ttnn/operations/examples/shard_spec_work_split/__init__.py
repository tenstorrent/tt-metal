# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

from .program_descriptor_with_inline_kernels import (
    MEMORY_LAYOUTS,
    VARIANTS,
    alias_eligible,
    create_program_descriptor,
    sharded_row_major_copy,
    shard_grid_cores,
    sharded_memory_config,
    tensor_shape,
)

__all__ = [
    "MEMORY_LAYOUTS",
    "VARIANTS",
    "alias_eligible",
    "create_program_descriptor",
    "sharded_row_major_copy",
    "shard_grid_cores",
    "sharded_memory_config",
    "tensor_shape",
]
