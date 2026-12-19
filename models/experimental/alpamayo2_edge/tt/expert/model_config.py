# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN action expert.

The expert runs one row per waypoint, its activations in L1. The actions the flow integrates stay
fp32 between steps: the Fourier features take sines of up to ``2 * pi * max_freq`` times an action,
which bf16 cannot resolve.
"""

import ttnn
from models.experimental.alpamayo2_edge.tt.matmul_config import Matmul1DConfig, MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import TILE, sharded_norm_program_config

EXPERT_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
ACTION_DTYPE = ttnn.float32
# Measured on a P100 for the 64 action tokens, the fastest of ttnn's default, 1D and 2D multicast and
# DRAM-sharded programs that read the activations interleaved in L1. The wide outputs take two column tiles per
# core: with 64 rows, more cores computing less beat fewer cores multicasting the input. The narrow ones with a
# long input split the two tile rows over the grid's rows as well and write the residual's blocks
# (``expert_residual_memory_config``); each block of their input costs a fixed sync, so they take few, large
# ones.
EXPERT_QKV_MATMUL = Matmul1DConfig(per_core_N=2, in0_block_w=8)
EXPERT_O_PROJ_MATMUL = MatmulConfig(
    in0_block_w=32, out_subblock_w=2, transpose_mcast=False, grid=(8, 2), sharded_output=True
)
EXPERT_FC1_MATMUL = Matmul1DConfig(per_core_N=2, in0_block_w=8)
EXPERT_FC2_MATMUL = MatmulConfig(
    in0_block_w=40, out_subblock_w=2, transpose_mcast=False, grid=(8, 2), sharded_output=True
)
# The in-proj trunk's linears: one output tile column per core, the bias and SiLU fused into the matmul.
ACTION_PROJ_MATMUL = Matmul1DConfig(per_core_N=1, in0_block_w=16)
# The expert attention runs as decode attention with each KV head one user whose query rows are its query heads'
# action tokens: decode attention splits a user's cache rows over cores and merges their partial softmaxes, where
# plain SDPA walks the whole cache per (head, query chunk) on one core. Measured fastest on a P100: chunks of 512
# rows over 7 cores per user, so a core holds one chunk.
SDPA_EXPERT_K_CHUNK = 512
SDPA_EXPERT_CORES_PER_USER = 7


def sdpa_expert_program_config(device) -> ttnn.SDPAProgramConfig:
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=SDPA_EXPERT_K_CHUNK,
        exp_approx_mode=True,
        max_cores_per_head_batch=SDPA_EXPERT_CORES_PER_USER,
    )


def expert_residual_memory_config(rows: int, hidden: int) -> ttnn.MemoryConfig:
    """The action tokens' residual ``[rows, hidden]`` block-sharded in L1 as o_proj and fc2 write their outputs,
    on their grid: the residual adds and the RMSNorms run on those blocks without resharding."""
    x, y = EXPERT_O_PROJ_MATMUL.grid
    return ttnn.create_sharded_memory_config(
        shape=(rows // y, hidden // x),
        core_grid=ttnn.CoreGrid(y=y, x=x),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def expert_norm_program_config(rows: int, hidden: int) -> ttnn.LayerNormShardedMultiCoreProgramConfig:
    """An expert norm on ``EXPERT_O_PROJ_MATMUL``'s grid: over ``expert_residual_memory_config``'s blocks,
    writing the same blocks, or over interleaved rows, which it reads and writes block by block."""
    x, y = EXPERT_O_PROJ_MATMUL.grid
    assert rows % (TILE * y) == 0 and hidden % (TILE * x) == 0, f"{rows} x {hidden} does not split into {x}x{y} blocks"
    return sharded_norm_program_config((x, y), rows // TILE // y, hidden // TILE // x)
