# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision, kernel and layout settings for the TTNN vision tower."""

import math
from dataclasses import dataclass

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b
# Activations stay in L1 for the whole forward; weights stream from DRAM.
ACTIVATION_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
# The residual stream is block-sharded with the sequence over 11 core columns and the
# 1152-wide hidden state (36 tiles) over 9 core rows: the most cores of the 11 x 10 grid
# that both dimensions divide evenly.
RESIDUAL_GRID = ttnn.CoreGrid(x=11, y=9)
# Fast GELU, fused into the matmul, for both the encoder MLP (tanh GELU in the reference) and the
# projector (erf GELU).
ACTIVATION = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0)
# Measured on a group's real frame windows; larger chunks no longer fit their circular
# buffers next to the group's activations in L1.
SDPA_Q_CHUNK = 64
SDPA_K_CHUNK = 256
# Rows per pass of the matmuls that read the residual stream unsharded; bounds each core's
# output block so the circular buffers fit in L1.
MATMUL_ROWS = 1056
PROJECTOR_MATMUL_ROWS = 352
# The projector folds four rows into one, and the result must still be whole tiles.
MERGE_ROWS = 4
SEQ_ALIGN = math.lcm(MERGE_ROWS * TILE, RESIDUAL_GRID.x * TILE, MATMUL_ROWS)
# Frames run through the tower in groups of at most this many patches, so a group's
# largest live set (the fused QKV output next to the split heads) fits in L1.
GROUP_MAX_PATCHES = SEQ_ALIGN


def padded_seq_len(num_patches: int) -> int:
    return math.ceil(num_patches / SEQ_ALIGN) * SEQ_ALIGN


def round_up_to_tile(n: int) -> int:
    return math.ceil(n / TILE) * TILE


def matmul_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def norm_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def sdpa_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )


def sdpa_program_config(device):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=SDPA_Q_CHUNK,
        k_chunk_size=SDPA_K_CHUNK,
        exp_approx_mode=False,
    )


def largest_divisor(n: int, limit: int) -> int:
    return max(d for d in range(1, limit + 1) if n % d == 0)


def sharded_memory_config(seq_len: int, width: int):
    """Block-sharded on the residual grid, column-major: the sequence along x, ``width`` along y."""
    grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(RESIDUAL_GRID.x - 1, RESIDUAL_GRID.y - 1))}
    )
    shard_shape = [seq_len // RESIDUAL_GRID.x, width // RESIDUAL_GRID.y]
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR),
    )


def residual_memory_config(seq_len: int, hidden: int):
    return sharded_memory_config(seq_len, hidden)


def residual_layernorm_program_config(seq_len: int, hidden: int):
    block_w = hidden // TILE // RESIDUAL_GRID.y
    return ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(RESIDUAL_GRID.x, RESIDUAL_GRID.y),
        subblock_w=largest_divisor(block_w, 4),
        block_h=seq_len // TILE // RESIDUAL_GRID.x,
        block_w=block_w,
        inplace=False,
    )


@dataclass(frozen=True)
class ShardedMatmul:
    """Block sizes of a matmul whose output is block-sharded on the residual grid.

    ``out_block_h`` splits each core's output block into row blocks, so the fp32
    accumulation buffer covers one row block instead of the whole block.
    """

    in0_block_w: int
    out_subblock_w: int
    out_block_h: int | None = None


# Measured per matmul on a 4224-row group with the model's L1 load. A subblock taller
# than one tile requires the subblock to span the whole per-core width, which none fits.
OUT_PROJ_MATMUL = ShardedMatmul(in0_block_w=4, out_subblock_w=4)
FC1_MATMUL = ShardedMatmul(in0_block_w=4, out_subblock_w=3, out_block_h=4)
FC2_MATMUL = ShardedMatmul(in0_block_w=3, out_subblock_w=4)


def sharded_matmul_program_config(seq_len: int, n: int, blocks: ShardedMatmul, fused_activation=None):
    """2D multicast matmul writing block-sharded output on the residual grid."""
    per_core_M = seq_len // TILE // RESIDUAL_GRID.x
    per_core_N = n // TILE // RESIDUAL_GRID.y
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(RESIDUAL_GRID.x, RESIDUAL_GRID.y),
        in0_block_w=blocks.in0_block_w,
        out_subblock_h=1,
        out_subblock_w=blocks.out_subblock_w,
        out_block_h=blocks.out_block_h,
        out_block_w=per_core_N if blocks.out_block_h else None,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        # Column-major shards: the sequence runs along the grid's x axis.
        transpose_mcast=True,
        fused_activation=fused_activation,
        fuse_batch=True,
    )


def as_weight(tensor, device, dtype=WEIGHT_DTYPE):
    """A ``[in, out]`` matmul weight or a ``[n]`` bias, tiled in DRAM."""
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, -1)
        dtype = ttnn.bfloat16
    return ttnn.as_tensor(
        tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
