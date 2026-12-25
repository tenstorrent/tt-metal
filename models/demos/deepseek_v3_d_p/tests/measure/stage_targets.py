# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared targets for 2,560-token calls on a Blackhole Galaxy 4×4 stage.

Keep the benchmark and the checkpoint comparison on the same constants.
Importing these tables does not instantiate any device parameters.
"""

# GLM-5.3 fused FFN, ring × ring. Median of seven slowest-chip program sums.
FFN_RING_RING_4X4_CEILING_US = 485

# Host milliseconds. Both KDA and full-indexer sparse MLA use a TP ring on X.
KDA_STAGE_MS = {
    ("SP4xTP4", "untraced"): 1.125,
    ("SP4xTP4", "traced"): 1.025,
}

# Sparse MLA tuple order is warm eager, warm traced, long eager, long traced.
WARM_CACHE_TOKENS = 51200
LONG_CACHE_TOKENS = 512000
DSA_STAGE_MS = {
    "kimi_k3_1": (1.73, 1.63, 3.55, 3.42),
    "glm_5_3": (2.49, 2.16, 3.97, 3.56),
    "glm_5_3-no_indexer": (1.93, 1.47, 1.72, 1.49),
    # Mistral Large 4's full-indexer RoPE layer 16 at its own layout (SP axis 0): mean of 3 runs on one tray half of
    # a 130 W Galaxy, 2026-12-11, synthetic weights. Run-to-run within ±0.5% (warm untraced
    # 2.325-2.347, traced 2.023-2.029; long untraced 8.425-8.469, traced 8.060-8.080), inside MARGIN.
    "mistral_large_4": (2.34, 2.03, 8.44, 8.07),
}

# Single-chunk host times in milliseconds, fastest eager then one traced replay.
MOE_STAGE_MS = {
    "kimi_k3_1-xy4-2560": (3.01, 2.94),
    "glm53-xy4-2560": (1.29, 1.20),
}

# Slowest-chip medians in microseconds, in BLOCK_OPS order. The 4x4 cases
# use a Y line and X ring. The xy4 cases use rings on both axes.
MOE_STAGE_US = {
    "glm53-4x4-2560": (317.3, 182.6, 998.2, 73.1),
    "glm53-xy4-2560": (199.2, 135.3, 871.6, 52.2),
    "kimi_k3_1-xy4-2560": (373.1, 78.8, 2308.5, 126.4),
    # Mistral Large 4 dispatch: 35 BFP8 replays on Blackhole 4x4 line x ring, 6,208-byte payload.
    # Mistral Large 4 tail: median of 35 traced replays on Blackhole 4x4 line x ring, 2026-12-19.
    # (Other ops: midpoints of 14 runs on one 130 W Galaxy (14 kW class), 7 per 4x4 tray half,
    # 2026-12-11 (see BAND_MARGINS). Host-bound: routed_experts_combine read 1287.4 us on another Galaxy (2026-12-07)
    # and GLM-5.3's combine +8.4% between the same two hosts, with no MoE block change)
    "mistral_large_4_stage-4x4-2560": (290.8, 94.9, 1400.4, 41.2),
    # Flash on both line × ring halves, median of fourteen rounds of five traced replays.
    "mistral_5_flash-4x4-2560": (314.8, 69.4, 1077.7, 51.5),
}

# Two-sided bands use a margin per program. Other cases use the one-sided
# default margin and the shared slack from moe_block_op_checks.
MOE_PERF_MARGIN = 0.05
MOE_STAGE_BANDS = {
    # Dispatch round medians were 92.8-95.9 us with BFP8 (seven rounds of five replays).
    # On the original 130 W Galaxy, 14 runs across both tray halves gave head 288.8-292.7,
    # combine 1383.8-1417.1 and tail 54.8-61.4 us. Host differences can exceed these bands.
    "mistral_large_4_stage-4x4-2560": (0.05, 0.05, 0.05, 0.10),
    # With the eight-owner tail, Flash dispatch varied from 67.2 to 74.2 us and tail from 50.5 to 52.6 us.
    "mistral_5_flash-4x4-2560": (0.05, 0.10, 0.05, 0.10),
}
