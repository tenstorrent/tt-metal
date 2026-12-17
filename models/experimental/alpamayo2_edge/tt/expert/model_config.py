# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN action expert.

The expert runs one row per waypoint, its activations in L1. The actions the flow integrates stay
fp32 between steps: the Fourier features take sines of up to ``2 * pi * max_freq`` times an action,
which bf16 cannot resolve.
"""

import ttnn
from models.experimental.alpamayo2_edge.tt.matmul_config import Matmul1DConfig, MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import TILE, sdpa_program_config, sharded_norm_program_config

EXPERT_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
ACTION_DTYPE = ttnn.float32
# Measured on a P100 for the 64 action tokens, the fastest of ttnn's default, 1D and 2D multicast and
# DRAM-sharded programs that each read and write the activations interleaved in L1. The wide outputs take six
# column tiles per core: with a 512-wide input, fewer cores multicasting it beat more cores computing less. The
# narrow ones with a long input split the two tile rows over the grid's rows as well.
EXPERT_QKV_MATMUL = Matmul1DConfig(per_core_N=6, in0_block_w=16)
EXPERT_O_PROJ_MATMUL = MatmulConfig(in0_block_w=16, transpose_mcast=False, grid=(8, 2))
EXPERT_FC1_MATMUL = Matmul1DConfig(per_core_N=6, in0_block_w=16)
EXPERT_FC2_MATMUL = MatmulConfig(in0_block_w=12, transpose_mcast=False, grid=(8, 2))
# Columns of cores the RMSNorm's blocks span, one row of cores per tile row: the fastest measured on a P100,
# its resharding in and out included.
EXPERT_NORM_COLUMNS = 4
# Every chunk size from 64 to 1024 rows measured within a few percent: each (head, query chunk) walks the
# whole cache on one core.
SDPA_EXPERT_K_CHUNK = 256


def sdpa_expert_program_config(device, rows: int):
    """The ``rows`` action tokens are one query chunk."""
    return sdpa_program_config(device, rows, SDPA_EXPERT_K_CHUNK)


def expert_norm_memory_config(rows: int, hidden: int) -> ttnn.MemoryConfig:
    """``[rows, hidden]`` block-sharded in L1: one tile row by ``hidden / EXPERT_NORM_COLUMNS`` per core."""
    return ttnn.create_sharded_memory_config(
        shape=(TILE, hidden // EXPERT_NORM_COLUMNS),
        core_grid=ttnn.CoreGrid(y=rows // TILE, x=EXPERT_NORM_COLUMNS),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def expert_norm_program_config(rows: int, hidden: int) -> ttnn.LayerNormShardedMultiCoreProgramConfig:
    """The RMSNorm over ``expert_norm_memory_config``'s blocks, writing the same blocks."""
    return sharded_norm_program_config((EXPERT_NORM_COLUMNS, rows // TILE), 1, hidden // TILE // EXPERT_NORM_COLUMNS)
