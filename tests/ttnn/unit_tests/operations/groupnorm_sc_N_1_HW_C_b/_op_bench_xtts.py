# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time bench of the XTTS v1 conditioning norm (Refinement 11; not collected by default: leading underscore).

    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/groupnorm_sc_N_1_HW_C_b/_op_bench_xtts.py

One op dispatch per case; DEVICE KERNEL DURATION [ns] per op row of the ops_perf_results CSV (row order = case
order). [1, 1, S, 1024] G=32 bf16 TILE, gamma + beta bf16 ROW_MAJOR, each S with (input, output) buffers
L1 -> L1 (the model's call), L1 -> DRAM and DRAM -> DRAM. No correctness check (test_..._out_mem.py owns that).
"""

import pytest
import torch
import ttnn

from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

PLACEMENTS = [
    pytest.param(ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, id="l1_to_l1"),
    pytest.param(ttnn.L1_MEMORY_CONFIG, None, id="l1_to_dram"),
    pytest.param(ttnn.DRAM_MEMORY_CONFIG, None, id="dram_to_dram"),
]


@pytest.mark.parametrize("in_cfg, out_cfg", PLACEMENTS)
@pytest.mark.parametrize("S", [505, 1024, 4096])
def test_bench_xtts(device, S, in_cfg, out_cfg):
    torch.manual_seed(0)
    C = 1024
    x = ttnn.from_torch(
        torch.randn((1, 1, S, C)).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in_cfg,
    )
    g, b = (
        ttnn.from_torch(
            torch.randn((1, 1, 1, C)).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for _ in range(2)
    )
    groupnorm_sc_N_1_HW_C_b(x, 32, gamma=g, beta=b, eps=1e-5, memory_config=out_cfg)
    ttnn.synchronize_device(device)
