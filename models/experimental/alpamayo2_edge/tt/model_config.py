# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision, kernel and layout settings for the TTNN vision tower on a Blackhole P100.

Activations are bf16 and weights bfloat8_b; every op runs at HiFi2. Matmuls and
LayerNorms accumulate in fp32.
"""

import math
from dataclasses import dataclass

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b
# Activations stay in L1 from the patch embedding to the projector; weights, inputs, masks,
# attention tails and each group's output tokens live in DRAM.
ACTIVATION_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
# GELU fused into the matmul; the parameter selects the fast approximation, which costs some PCC.
ACTIVATION = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0)


@dataclass(frozen=True)
class SdpaConfig:
    """Dense attention over a batch of up to ``frames`` equally sized frames."""

    frames: int
    q_chunk: int
    k_chunk: int

    def program_config(self, device):
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=self.q_chunk,
            k_chunk_size=self.k_chunk,
            exp_approx_mode=False,
        )


# Per tile-padded frame length, measured with the group's fused QKV output and residual
# stream live in L1. The keys are the camera frames of a 1080 x 1920 capture: 364 patches
# (cross and rear cameras) pad to 384 rows, 720 (front wide and tele) to 736. Any other
# frame size runs one frame per call on the default.
SDPA_CONFIGS = {384: SdpaConfig(6, 64, 384), 736: SdpaConfig(2, 256, 128)}
DEFAULT_SDPA_CONFIG = SdpaConfig(1, 128, 128)


def sdpa_config(frame_rows: int) -> SdpaConfig:
    return SDPA_CONFIGS.get(frame_rows, DEFAULT_SDPA_CONFIG)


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
        math_fidelity=ttnn.MathFidelity.HiFi2,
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


def largest_divisor(n: int, limit: int) -> int:
    return max(d for d in range(1, limit + 1) if n % d == 0)


def residual_grid(device, hidden_size: int) -> ttnn.CoreGrid:
    """The residual stream's grid: the sequence over every core column, the hidden state over
    the most core rows its tiles split over evenly (11 x 9 on a P100)."""
    grid = device.compute_with_storage_grid_size()
    residual = ttnn.CoreGrid(x=grid.x, y=largest_divisor(hidden_size // TILE, grid.y))
    check_measured_configs(grid, residual)
    return residual


def check_measured_configs(device_grid, residual: ttnn.CoreGrid):
    """The matmul configs below are measured on a P100; fail here, not inside an op, on a grid
    they do not fit."""
    group_tiles = GROUP_SEQ_LEN // TILE
    assert group_tiles % residual.x == 0, f"a {GROUP_SEQ_LEN}-row group does not split over {residual.x} core columns"
    for name, config, rows in (
        ("QKV", QKV_MATMUL, GROUP_SEQ_LEN),
        ("fc1", FC1_MATMUL, GROUP_SEQ_LEN),
        ("projector fc1", PROJECTOR_FC1_MATMUL, GROUP_SEQ_LEN // 4),
    ):
        m_cores = residual.x if config.transpose_mcast else residual.y
        per_core_m = math.ceil(rows // TILE / m_cores)
        assert (
            per_core_m % config.out_block_h == 0
        ), f"{name}: {per_core_m} tile rows per core do not split into row blocks of {config.out_block_h}"
    for name, config in (("patch embedding", PATCH_EMBED_MATMUL), ("out_proj", OUT_PROJ_MATMUL)):
        x, y = config.grid
        assert (
            x <= device_grid.x and y <= device_grid.y
        ), f"{name} runs on {x} x {y} cores, the device has {device_grid.x} x {device_grid.y}"


def check_whole_tiles(seq_len: int, width: int, residual: ttnn.CoreGrid):
    assert (
        seq_len % (residual.x * TILE) == 0 and width % (residual.y * TILE) == 0
    ), f"[{seq_len}, {width}] does not split into whole tiles over the {residual.x} x {residual.y} residual grid"


def sharded_memory_config(seq_len: int, width: int, residual: ttnn.CoreGrid):
    """Block-sharded on the residual grid, column-major: the sequence along x, ``width`` along y."""
    check_whole_tiles(seq_len, width, residual)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(residual.x - 1, residual.y - 1))})
    shard_shape = [seq_len // residual.x, width // residual.y]
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR),
    )


def residual_layernorm_program_config(seq_len: int, hidden: int, residual: ttnn.CoreGrid):
    check_whole_tiles(seq_len, hidden, residual)
    block_w = hidden // TILE // residual.y
    return ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(residual.x, residual.y),
        subblock_w=largest_divisor(block_w, 4),
        block_h=seq_len // TILE // residual.x,
        block_w=block_w,
        inplace=False,
    )


@dataclass(frozen=True)
class MatmulConfig:
    """One matmul's 2D multicast program config.

    With ``transpose_mcast`` the rows run along the grid's x axis and the output
    columns along y, matching the residual grid's column-major shards; otherwise
    the other way round. Without a ``grid`` it runs on the residual grid. ``max_rows``
    runs the rows in passes of that many, as the batch dimension of the reshaped input.
    ``out_block_h`` splits each core's output block into row blocks so the fp32
    accumulation buffer covers one row block. ``sharded_output`` writes the output
    block-sharded on the residual grid.
    """

    in0_block_w: int
    out_subblock_w: int
    transpose_mcast: bool
    grid: tuple[int, int] | None = None
    max_rows: int | None = None
    out_block_h: int | None = None
    sharded_output: bool = False

    def __post_init__(self):
        # The sharded output spec covers all rows as one pass.
        assert not (self.max_rows and self.sharded_output), "max_rows cannot be combined with sharded_output"

    def program_config(self, rows: int, n: int, residual: ttnn.CoreGrid, fused_activation=None):
        grid = self.grid or (residual.x, residual.y)
        mt, nt = rows // TILE, n // TILE
        m_cores, n_cores = grid if self.transpose_mcast else grid[::-1]
        per_core_M = math.ceil(mt / m_cores)
        per_core_N = math.ceil(nt / n_cores)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=grid,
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


# Every group runs at one sequence length, its frames packed into at most this many
# tile-padded rows. The size is bounded by L1: a group's largest live set, the fused QKV
# output beside the split heads, has to fit. On a P100 it is 12 tile rows per residual-grid
# column, which the QKV and fc1 output row blocks of 4 divide, and after the projector's
# 4-to-1 merge 33 tile rows, 4 per core on the residual grid's 9 rows, which
# PROJECTOR_FC1's out_block_h of 2 divides.
GROUP_SEQ_LEN = 132 * TILE

# Block sizes measured per matmul on a P100, on a GROUP_SEQ_LEN-row group with the model's
# L1 load. out_subblock_h is 1: a taller subblock must span the whole per-core width, and every
# per-core width here is at least the 4 tiles the fp32 destination holds. A 1152-wide
# output is 36 tiles, which 9 cores split evenly and 10 or 11 do not, so those matmuls
# use 9 columns or rows of cores.
# Four passes of a quarter group each, the fastest measured; unrelated to the projector's
# 2x2 merge.
PATCH_EMBED_MATMUL = MatmulConfig(
    in0_block_w=4, out_subblock_w=4, transpose_mcast=False, grid=(9, 9), max_rows=GROUP_SEQ_LEN // 4
)
QKV_MATMUL = MatmulConfig(in0_block_w=2, out_subblock_w=4, transpose_mcast=True, out_block_h=4)
# Its input is the 16 heads side by side, each head_dim of 72 padded to 96: 1536 wide
# (48 tiles), which does not split over the residual grid's 9 rows on a P100. It runs on
# interleaved L1 and its output is resharded into the residual stream.
OUT_PROJ_MATMUL = MatmulConfig(in0_block_w=4, out_subblock_w=4, transpose_mcast=False, grid=(9, 10))
FC1_MATMUL = MatmulConfig(in0_block_w=4, out_subblock_w=3, transpose_mcast=True, out_block_h=4, sharded_output=True)
FC2_MATMUL = MatmulConfig(in0_block_w=3, out_subblock_w=4, transpose_mcast=True, sharded_output=True)
# The projector runs a group's GROUP_SEQ_LEN / 4 merged rows in one pass on the residual
# grid, so a core holds several tile rows (up to four on a P100) and reuses each weight
# block across them.
PROJECTOR_FC1_MATMUL = MatmulConfig(in0_block_w=4, out_subblock_w=3, transpose_mcast=False, out_block_h=2)
PROJECTOR_FC2_MATMUL = MatmulConfig(in0_block_w=8, out_subblock_w=3, transpose_mcast=False)


def as_weight(tensor, device):
    """A ``[in, out]`` matmul weight, tiled in DRAM."""
    return ttnn.as_tensor(
        tensor, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def as_bias(tensor, device):
    """A ``[n]`` bias as ``[1, n]`` bf16 tiles in DRAM; biases stay bf16 whatever the weight format."""
    return ttnn.as_tensor(
        tensor.reshape(1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
