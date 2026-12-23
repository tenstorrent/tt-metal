# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Klein's matmul blockings per parallel layout, registered into utils/matmul's tables: the fused proj_out
configs and the SP8 x TP4 MLP blockings when this module is imported, the per-layout exact-shape rows through
register_split_matmul_configs when a transformer is built for that layout."""

from __future__ import annotations

import ttnn

from ....utils.matmul import (
    FusedMMRSConfig,
    _compute_heuristic_blocking,
    _same_m_per_core_match,
    grid_12_9_configs,
    register_fused_mmrs_configs,
    register_matmul_configs,
    register_shape_configs,
)

# proj_out at 4096x4096, for each text bucket. N block 8 covers all 8 N tiles of a core, with a 1x4 subblock and a
# 3-block L1 window. The K order does not change, so the output is bit-identical to the 2x2 default.
BLOCK_PROJ_OUT_MMRS_CONFIG_4096PX = FusedMMRSConfig(
    compute_with_storage_grid_size=ttnn.CoreCoord(12, 8),
    M_block_size=6,
    K_block_size=8,
    N_block_size=8,
    subblock_h=1,
    subblock_w=4,
    num_buffers_per_channel=None,
    chunk_width_in_mm_blocks=1,
    mm_window_blocks=3,
)
register_fused_mmrs_configs(
    {ttnn.CoreCoord(12, 10): {(m, 3072, 3072): BLOCK_PROJ_OUT_MMRS_CONFIG_4096PX for m in (8192, 8320, 8960)}}
)


SP4_TP2_LOCAL_ROWS = (
    2048,
    2304,
    2560,
    3072,
    4096,
    4352,
    4608,
    5120,
    5376,
    5632,
    6144,
    8448,
    8704,
    9216,
    16384,
    16640,
    16896,
    17408,
    17920,
    18432,
    20736,
    20992,
    21504,
)
# SP8 x TP4 MLP shapes (M, 3072, N) whose heuristic blocking overflows L1 on the 12x9 worker grid of a Galaxy. M is the
# single stage's rows per device: (image + reference bucket + text bucket) / 8, e.g. 4608 = 2048 output + a 4 MP
# reference bucket + 4096 text rows, 10368 = 4096 output + a 4 MP reference bucket + 1024 text rows; the blockings
# follow the neighbouring shapes
SP8_TP4_QKV_MLP_IN_BLOCKINGS = {
    (2560, 3072, 4608): (4, 8, 16, (1, 4)),
    (3072, 3072, 4608): (4, 8, 16, (1, 4)),
    (4224, 3072, 2304): (4, 8, 8, (1, 4)),
    (4224, 3072, 4608): (4, 8, 16, (1, 4)),
    (4352, 3072, 2304): (4, 8, 8, (1, 4)),
    (4352, 3072, 4608): (4, 8, 16, (1, 4)),
    (4608, 3072, 2304): (4, 8, 8, (1, 4)),
    (4608, 3072, 4608): (4, 8, 16, (1, 4)),
    (8192, 3072, 2304): (11, 8, 8, (1, 4)),
    (8192, 3072, 4608): (6, 8, 16, (1, 4)),
    (8448, 3072, 2304): (8, 8, 8, (1, 4)),
    (8448, 3072, 4608): (6, 8, 16, (1, 4)),
    (8704, 3072, 2304): (8, 8, 8, (1, 4)),
    (8704, 3072, 4608): (6, 8, 16, (1, 4)),
    (9216, 3072, 2304): (8, 8, 8, (1, 4)),
    (9216, 3072, 4608): (6, 8, 16, (1, 4)),
    (10368, 3072, 2304): (8, 8, 8, (1, 4)),
    (10368, 3072, 4608): (6, 8, 16, (1, 4)),
    (10496, 3072, 2304): (8, 8, 8, (1, 4)),
    (10496, 3072, 4608): (6, 8, 16, (1, 4)),
    (10752, 3072, 2304): (8, 8, 8, (1, 4)),
    (10752, 3072, 4608): (6, 8, 16, (1, 4)),
}
register_matmul_configs({"12x9": SP8_TP4_QKV_MLP_IN_BLOCKINGS})
# SP4 x TP2 (DP4) uses M_block 6 at the single-stage row counts of the served sizes and buckets, and at 4096 and 16384
# image rows, where SP8 x TP4 has no entry of the same shape. At N 4608, rows 2048 and 2304 keep the heuristic.
# These are registered for SP4 x TP2 only, because DP4's QKV shares N 4608 with SP8 x TP4's MLP-in.
SP4_TP2_QKV_MLP_IN_BLOCKINGS = {
    (m, 3072, n): (6, 8, 16, (1, 4))
    for m in SP4_TP2_LOCAL_ROWS
    for n in (4608, 9216)
    if (n == 9216 or m not in (2048, 2304)) and (m, 3072, n) not in SP8_TP4_QKV_MLP_IN_BLOCKINGS
}


# Some (M, 3072, N) shapes have no entry, and their heuristic blocking overflows L1 on the 12x9 grid. The 10-reference
# early stage has 5120 rows at every output size and got 14x8x8; 2048 and 4096 with 2 references got 9x8x16 and
# 16x8x16. A blocking fits while its block tiles (M*K + K*N + M*N) stay at 272 or fewer: 6x8x16 (272) runs and 14x8x8
# (288) does not. Above 272, the heuristic's M_block is cut to fit 240 tiles, which gives 11x8x8 and 4x8x16. Shapes
# with an entry, or at 272 tiles or fewer, keep their blocking.
L1_MAX_MATMUL_BLOCK_TILES = 272
L1_CAPPED_MATMUL_BLOCK_TILES = 240


def _l1_capped_blocking(m: int, k: int, n: int) -> tuple | None:
    mb, kb, nb, (_, sub_w) = _compute_heuristic_blocking(m, k, n, 12, 9)
    if mb * kb + kb * nb + mb * nb <= L1_MAX_MATMUL_BLOCK_TILES:
        return None
    return (L1_CAPPED_MATMUL_BLOCK_TILES - kb * nb) // (kb + nb), kb, nb, (1, sub_w)


register_matmul_configs(
    {
        "12x9": {
            (m, 3072, n): blocking
            for m in range(128, 32768 + 1, 128)
            for n in (2304, 4608, 9216)
            if (m, 3072, n) not in grid_12_9_configs
            and _same_m_per_core_match(grid_12_9_configs, m, 3072, n, 12) is None
            and (blocking := _l1_capped_blocking(m, 3072, n)) is not None
        }
    }
)
# SP8 x TP4 all-gather matmul configs for exact per-device shapes. They are keyed by TP, so the transformer registers
# them for that layout only. The K block matches the default config, so the output does not change. They cover QKV
# (N 2304) and MLP-in (N 4608) at the text, reference and image rows of 1024, 2048 and 4096, and fuse_qkv_mlp_in
# (N 6912) at 13440 rows. Most use 10 of the 12 M cores, and QKV uses N block 8.
SP8_TP4_AGMM_SHAPE_CONFIGS = {
    (128, 3072, 2304, 4): ((12, 9), (1, 8, 8, (1, 2)), 16),
    (512, 3072, 2304, 4): ((10, 9), (2, 8, 8, (2, 1)), 24),
    (640, 3072, 2304, 4): ((12, 8), (2, 8, 9, (2, 1)), 8),
    (2048, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 2)), 24),
    (2176, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 4)), 8),
    (2688, 3072, 2304, 4): ((10, 9), (6, 8, 8, (1, 4)), 8),
    (2688, 3072, 4608, 4): ((12, 9), (7, 8, 16, (1, 4)), 16),
    (3200, 3072, 2304, 4): ((10, 9), (5, 8, 8, (1, 2)), 16),
    (3200, 3072, 4608, 4): ((10, 9), (5, 8, 16, (1, 4)), 24),
    (4224, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 4)), 16),
    (4224, 3072, 4608, 4): ((12, 9), (6, 8, 16, (1, 4)), 16),
    (5120, 3072, 2304, 4): ((10, 9), (6, 8, 8, (2, 1)), 16),
    (5760, 3072, 2304, 4): ((10, 9), (6, 8, 8, (1, 4)), 24),
    (5760, 3072, 4608, 4): ((12, 9), (5, 8, 16, (1, 4)), 24),
    (13440, 3072, 6912, 4): ((12, 9), (6, 8, 8, (1, 4)), 24),
}


# SP4 x TP2 configs for exact shapes. Their keys hold the TP size or the grid rather than the layout, so the
# transformer registers them for DP4 groups only. The K block matches the default config, so the output does not
# change. They cover QKV (N 4608), MLP-in (N 9216) and proj_out's matmul (K 6144) at the text, reference and
# single-stage rows of 1024 and 2048 with 0-10 references and of 4096 with 1-4 references.
SP4_TP2_AGMM_SHAPE_CONFIGS = {
    (256, 3072, 4608, 2): ((10, 9), (1, 8, 8, (1, 4)), 24),
    (256, 3072, 9216, 2): ((10, 9), (1, 8, 8, (1, 4)), 8),
    (512, 3072, 4608, 2): ((10, 9), (2, 8, 8, (1, 4)), 24),
    (512, 3072, 9216, 2): ((10, 9), (2, 8, 8, (1, 4)), 24),
    (1024, 3072, 4608, 2): ((12, 9), (3, 8, 8, (1, 4)), 24),
    (1024, 3072, 9216, 2): ((11, 9), (3, 8, 8, (1, 2)), 16),
    (1280, 3072, 4608, 2): ((10, 9), (4, 8, 8, (1, 2)), 8),
    (1280, 3072, 9216, 2): ((10, 9), (4, 8, 8, (4, 1)), 24),
    (2048, 3072, 9216, 2): ((11, 9), (6, 8, 16, (1, 4)), 24),
    (3328, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 2)), 24),
    (3328, 3072, 9216, 2): ((11, 9), (5, 8, 16, (1, 4)), 24),
    (4352, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
    (5376, 3072, 9216, 2): ((12, 9), (7, 8, 16, (1, 4)), 8),
    (6400, 3072, 4608, 2): ((10, 9), (5, 8, 16, (1, 4)), 16),
    (6400, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 2)), 8),
    (10240, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 16),
    (11520, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
    (11520, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 8),
    (14592, 3072, 4608, 2): ((11, 9), (6, 8, 16, (2, 2)), 24),
    (14592, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
}
SP4_TP2_PROJ_OUT_MATMUL_CONFIGS = {
    (2048, 6144, 3072, 12, 10): (4, 8, 8, (4, 1)),
    (3328, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (4096, 6144, 3072, 12, 10): (6, 8, 8, (1, 4)),
    (4352, 6144, 3072, 12, 10): (6, 8, 8, (2, 2)),
    (6400, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (10240, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (18688, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
}


def register_split_matmul_configs(sp_factor: int, tp_factor: int) -> None:
    if (sp_factor, tp_factor) == (8, 4):
        register_shape_configs(agmm=SP8_TP4_AGMM_SHAPE_CONFIGS)
    elif (sp_factor, tp_factor) == (4, 2):
        register_matmul_configs({"12x9": SP4_TP2_QKV_MLP_IN_BLOCKINGS})
        register_shape_configs(agmm=SP4_TP2_AGMM_SHAPE_CONFIGS, matmul=SP4_TP2_PROJ_OUT_MATMUL_CONFIGS)
