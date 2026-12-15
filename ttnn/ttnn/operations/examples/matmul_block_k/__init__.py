# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

from .program_descriptor_with_inline_kernels import (
    FIDELITIES,
    ROW_MOP_VARIANTS,
    VARIANTS,
    allocate_output,
    check_l1_fit,
    create_program_descriptor,
    create_sharded_memory_config,
    dest_tiles,
    matmul_block_k,
    variant_supported,
)

__all__ = [
    "FIDELITIES",
    "ROW_MOP_VARIANTS",
    "VARIANTS",
    "allocate_output",
    "check_l1_fit",
    "create_program_descriptor",
    "create_sharded_memory_config",
    "dest_tiles",
    "matmul_block_k",
    "variant_supported",
]
