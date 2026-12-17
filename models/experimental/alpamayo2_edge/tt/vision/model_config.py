# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts and block sizes of the TTNN vision tower on a Blackhole P100."""

import math
from dataclasses import dataclass

import ttnn
from models.experimental.alpamayo2_edge.tt.matmul_config import MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import (
    TILE,
    Precision,
    largest_divisor,
    sdpa_program_config,
    sharded_norm_program_config,
)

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
        return sdpa_program_config(device, self.q_chunk, self.k_chunk)


# Per tile-padded frame length, measured on a stream prompt's new frames, one per camera,
# largest first: two 736-row frames, then four 384-row ones. The keys are the camera frames of
# a 1080 x 1920 capture: 364 patches (cross and rear cameras) pad to 384 rows, 720 (front wide
# and tele) to 736. Any other frame size runs one frame per call on the default.
SDPA_CONFIGS = {384: SdpaConfig(4, 128, 128), 736: SdpaConfig(2, 256, 128)}
DEFAULT_SDPA_CONFIG = SdpaConfig(1, 128, 128)


def sdpa_config(frame_rows: int) -> SdpaConfig:
    return SDPA_CONFIGS.get(frame_rows, DEFAULT_SDPA_CONFIG)


def residual_grid(device, hidden_size: int) -> ttnn.CoreGrid:
    """The residual stream's grid: a group's tile rows over the most core columns they split over evenly, the
    hidden state over the most core rows its tiles split over evenly (10 x 9 on a P100)."""
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreGrid(
        x=largest_divisor(GROUP_SEQ_LEN // TILE, grid.x), y=largest_divisor(hidden_size // TILE, grid.y)
    )


def check_group_configs(device_grid, residual: ttnn.CoreGrid, matmuls: "VisionMatmuls"):
    """The matmul configs below are measured on a P100; fail here, not inside an op, on a grid
    they do not fit."""
    group_tiles = GROUP_SEQ_LEN // TILE
    assert group_tiles % residual.x == 0, f"a {GROUP_SEQ_LEN}-row group does not split over {residual.x} core columns"
    for name, config, rows in (
        ("QKV", matmuls.qkv, GROUP_SEQ_LEN),
        ("fc1", matmuls.fc1, GROUP_SEQ_LEN),
        ("projector fc1", PROJECTOR_FC1_MATMUL, MERGED_GROUP_ROWS),
    ):
        grid = config.grid or (residual.x, residual.y)
        m_cores = grid[0] if config.transpose_mcast else grid[1]
        per_core_m = math.ceil(rows // TILE / m_cores)
        assert (
            config.out_block_h is None or per_core_m % config.out_block_h == 0
        ), f"{name}: {per_core_m} tile rows per core do not split into row blocks of {config.out_block_h}"
    for name, config in (
        ("patch embedding", PATCH_EMBED_MATMUL),
        ("out_proj", matmuls.out_proj),
        ("projector fc1", PROJECTOR_FC1_MATMUL),
        ("projector fc2", PROJECTOR_FC2_MATMUL),
    ):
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
    return sharded_norm_program_config(
        (residual.x, residual.y), seq_len // TILE // residual.x, hidden // TILE // residual.y
    )


# Every group runs at one sequence length, its frames packed into at most this many
# tile-padded rows. A stream prompt encodes each camera's newest frame, 94 tile rows with the
# driving cameras' frame sizes; the group is the smallest above that whose tile rows split
# evenly over most of a P100's 11 core columns (10) and whose 4-to-1 merge is whole tiles, so
# a stream's steady state runs one group with little padding.
GROUP_SEQ_LEN = 100 * TILE
# The patch merger's rows per group: the configs below are measured for 2x2 patches per token.
PATCHES_PER_TOKEN = 4
MERGED_GROUP_ROWS = GROUP_SEQ_LEN // PATCHES_PER_TOKEN

# Block sizes measured per matmul on a P100, on a GROUP_SEQ_LEN-row group with the model's
# L1 load. out_subblock_h is 1: a sharded output's taller subblock must span the whole
# per-core width, and every per-core width here is at least the 4 tiles the fp32
# destination holds. A 1152-wide output is 36 tiles, which 9 cores split evenly and 10 or
# 11 do not, so those matmuls use 9 columns or rows of cores.
# Four passes of a quarter group each, the fastest measured; unrelated to the projector's
# 2x2 merge.
PATCH_EMBED_MATMUL = MatmulConfig(
    in0_block_w=4, out_subblock_w=4, transpose_mcast=False, grid=(9, 9), max_rows=GROUP_SEQ_LEN // 4
)
# The projector runs a group's GROUP_SEQ_LEN / 4 merged rows in one pass, interleaved in L1, so
# a core holds several tile rows and reuses each weight block across them. Its output widths,
# 144 and 64 tiles, split into the subblocks below over 11 core columns and not over 10.
PROJECTOR_FC1_MATMUL = MatmulConfig(in0_block_w=4, out_subblock_w=3, transpose_mcast=False, grid=(11, 9))
PROJECTOR_FC2_MATMUL = MatmulConfig(in0_block_w=8, out_subblock_w=3, transpose_mcast=False, grid=(11, 9))


@dataclass(frozen=True)
class VisionMatmuls:
    """The encoder layer's matmul configs, which depend on the tower's precision.

    out_proj's input is the 16 heads side by side, each head_dim of 72 padded to 96: 1536 wide (48 tiles),
    which does not split over the residual grid's 9 rows on a P100. It runs on interleaved L1 and its
    output is resharded into the residual stream.
    """

    qkv: MatmulConfig
    out_proj: MatmulConfig
    fc1: MatmulConfig
    fc2: MatmulConfig


def vision_matmuls(precision: Precision) -> VisionMatmuls:
    if precision.vision_activations != ttnn.bfloat16 and not precision.vision.fp32_accumulation:
        # bf8 activations halve the circular buffers and bf16 accumulation holds 8 destination tiles, so
        # whole per-core blocks and wider subblocks fit.
        return VisionMatmuls(
            qkv=MatmulConfig(in0_block_w=4, out_subblock_w=8, transpose_mcast=True),
            out_proj=MatmulConfig(in0_block_w=8, out_subblock_w=4, transpose_mcast=False, grid=(9, 10)),
            fc1=MatmulConfig(in0_block_w=4, out_subblock_w=5, transpose_mcast=True, sharded_output=True),
            fc2=MatmulConfig(in0_block_w=5, out_subblock_w=4, transpose_mcast=True, sharded_output=True),
        )
    return VisionMatmuls(
        qkv=MatmulConfig(in0_block_w=2, out_subblock_w=4, transpose_mcast=True, out_block_h=2),
        out_proj=MatmulConfig(in0_block_w=4, out_subblock_w=4, transpose_mcast=False, grid=(9, 10)),
        fc1=MatmulConfig(in0_block_w=4, out_subblock_w=3, transpose_mcast=True, out_block_h=2, sharded_output=True),
        fc2=MatmulConfig(in0_block_w=3, out_subblock_w=4, transpose_mcast=True, sharded_output=True),
    )
