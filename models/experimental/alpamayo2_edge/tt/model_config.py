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
# Dense attention over a batch of equally sized frames, (q_chunk, k_chunk) per padded frame
# length, measured on the camera frames with their padded keys masked.
SDPA_CHUNKS = {384: (128, 128), 736: (128, 128)}
# Frames per dense attention call are capped at this many rows, so the call's slices of
# Q, K and V fit in L1 next to the group's heads.
ATTENTION_SEGMENT_MAX_ROWS = 2048


def padded_seq_len(num_patches: int) -> int:
    assert num_patches <= GROUP_SEQ_LEN, f"{num_patches} patches do not fit a {GROUP_SEQ_LEN}-row group"
    return GROUP_SEQ_LEN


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


def sdpa_program_config(device, frame_rows: int):
    q_chunk, k_chunk = SDPA_CHUNKS.get(frame_rows, (128, 128))
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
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
class MatmulConfig:
    """One matmul's 2D multicast program config.

    With ``transpose_mcast`` the rows run along the grid's x axis and the output
    columns along y, matching the residual grid's column-major shards; otherwise
    the other way round. ``max_rows`` runs the rows in passes of that many, as the
    batch dimension of the reshaped input, so each core's output block fits in L1.
    ``out_block_h`` splits each core's output block into row blocks so the fp32
    accumulation buffer covers one row block. ``sharded_output`` writes the output
    block-sharded on the residual grid.
    """

    grid: tuple[int, int]
    in0_block_w: int
    out_subblock_w: int
    transpose_mcast: bool
    max_rows: int | None = None
    out_block_h: int | None = None
    sharded_output: bool = False

    def program_config(self, rows: int, n: int, fused_activation=None):
        mt, nt = rows // TILE, n // TILE
        m_cores, n_cores = self.grid if self.transpose_mcast else self.grid[::-1]
        per_core_M = math.ceil(mt / m_cores)
        per_core_N = math.ceil(nt / n_cores)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=self.grid,
            in0_block_w=self.in0_block_w,
            out_subblock_h=1,
            out_subblock_w=self.out_subblock_w,
            out_block_h=self.out_block_h,
            out_block_w=per_core_N if self.out_block_h else None,
            per_core_M=per_core_M,
            per_core_N=per_core_N,
            transpose_mcast=self.transpose_mcast,
            fused_activation=fused_activation,
            fuse_batch=self.max_rows is None,
        )


# Block sizes measured per matmul on a 4224-row group with the model's L1 load. A subblock
# taller than one tile needs the subblock to span the whole per-core width, which none fits.
# The residual grid is 11 x 9; matmuls that read and write interleaved L1 use the device's
# 11 x 10 where their shapes divide.
_RESIDUAL = (RESIDUAL_GRID.x, RESIDUAL_GRID.y)
PATCH_EMBED_MATMUL = MatmulConfig((9, 9), in0_block_w=4, out_subblock_w=4, transpose_mcast=False, max_rows=1056)
QKV_MATMUL = MatmulConfig(_RESIDUAL, in0_block_w=2, out_subblock_w=4, transpose_mcast=True, out_block_h=4)
# Its 1536-wide input does not split over the residual grid's 9 rows, so it runs on
# interleaved L1 and the output is resharded into the residual stream.
OUT_PROJ_MATMUL = MatmulConfig((9, 10), in0_block_w=4, out_subblock_w=4, transpose_mcast=False)
FC1_MATMUL = MatmulConfig(
    _RESIDUAL, in0_block_w=4, out_subblock_w=3, transpose_mcast=True, out_block_h=4, sharded_output=True
)
FC2_MATMUL = MatmulConfig(_RESIDUAL, in0_block_w=3, out_subblock_w=4, transpose_mcast=True, sharded_output=True)
# The projector's few rows (1056 tokens per group) leave nothing to share each weight block
# across when spread one tile row per core; two tile rows per core on 6 grid rows reuse it.
PROJECTOR_FC1_MATMUL = MatmulConfig((11, 6), in0_block_w=4, out_subblock_w=3, transpose_mcast=False, max_rows=352)
PROJECTOR_FC2_MATMUL = MatmulConfig((11, 6), in0_block_w=4, out_subblock_w=3, transpose_mcast=False, max_rows=352)

# Every group runs at one sequence length: 12 tile rows per residual-grid column, which the
# QKV and fc1 output row blocks divide. The projector folds four rows into one and
# runs them in passes of 352, so 4224 / 4 must split into those passes too.
GROUP_SEQ_LEN = RESIDUAL_GRID.x * TILE * 12
assert (GROUP_SEQ_LEN // 4) % PROJECTOR_FC1_MATMUL.max_rows == 0
# Frames are packed into groups of at most this many patches.
GROUP_MAX_PATCHES = GROUP_SEQ_LEN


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
