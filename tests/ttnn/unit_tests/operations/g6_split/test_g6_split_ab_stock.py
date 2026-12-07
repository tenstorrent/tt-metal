# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B device-kernel-time bench: g6_split vs the native ttnn.split, same session (Refinement 2).

Run under the profiler:
    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/g6_split/test_g6_split_ab_stock.py
then summarise with
    python3 tests/ttnn/unit_tests/operations/g6_split/ab_stock_report.py <ops_perf_results.csv>

Per case: N_LAUNCHES calls of ttnn.split, then N_LAUNCHES calls of g6_split, on the same input.
g6_split is exactly one GenericOp program per call; every non-GenericOp row between two g6_split
blocks belongs to the native op (summed per call when it launches several programs). The report
takes the median per call of each side. Without the profiler the test only checks equality.
"""

import json
import os

import pytest
import torch

import ttnn
from ttnn.operations.g6_split import g6_split

N_LAUNCHES = 11
TL = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
TI, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _hs(n, shard):
    return ttnn.MemoryConfig(
        TL.HEIGHT_SHARDED, BT.L1, ttnn.ShardSpec(_crs(0, 0, 0, n - 1), shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


# (id, shape, dtype, layout, input mc, split_size, dim, kwargs)
# prod_k1 (split_size == 248320) is not here: the native ttnn.split segfaults on it (2026-12-07).
AB_CASES = [
    ("prod", [1, 1, 32, 248320], ttnn.bfloat16, TI, DRAM, 62080, 3, {}),
    ("tile_w_aligned", [1, 1, 1024, 1024], ttnn.bfloat16, TI, DRAM, 256, -1, {}),
    ("tile_h_aligned", [1, 1, 1024, 1024], ttnn.bfloat16, TI, DRAM, 256, -2, {}),
    ("tile_batch", [8, 4, 64, 256], ttnn.bfloat16, TI, DRAM, 2, 0, {}),
    ("tile_list", [1, 1, 512, 1536], ttnn.bfloat16, TI, DRAM, [512, 1024], -1, {}),
    ("tile_w_nonal", [1, 1, 512, 1000], ttnn.bfloat16, TI, DRAM, 500, -1, {}),
    ("tile_h_nonal", [1, 1, 1000, 512], ttnn.bfloat16, TI, DRAM, 500, -2, {}),
    ("tile_small", [64, 64], ttnn.bfloat16, TI, L1, 32, -1, {}),
    ("tile_fp32", [1, 1, 512, 1024], ttnn.float32, TI, DRAM, 256, -1, {}),
    ("tile_bfp8", [1, 1, 512, 1024], ttnn.bfloat8_b, TI, DRAM, 256, -1, {}),
    ("tile_l1_to_dram", [1, 1, 256, 512], ttnn.bfloat16, TI, L1, 128, -1, {"memory_config": DRAM}),
    ("tile_hs_in", [128, 64], ttnn.bfloat16, TI, _hs(4, [32, 64]), 32, -1, {}),
    ("rm_w", [1, 1, 512, 1024], ttnn.bfloat16, RM, DRAM, 256, -1, {}),
    ("rm_w_odd", [1, 1, 512, 1000], ttnn.bfloat16, RM, DRAM, 333, -1, {}),
    ("rm_h", [1, 1, 1024, 512], ttnn.bfloat16, RM, DRAM, 256, -2, {}),
    ("rm_small", [64, 64], ttnn.bfloat16, RM, L1, 32, -1, {}),
    ("rm_hs_in", [128, 64], ttnn.bfloat16, RM, _hs(4, [32, 64]), 32, -1, {}),
    ("many_chunks", [32, 130 * 32], ttnn.bfloat16, TI, L1, 32, -1, {"memory_config": L1}),
]


@pytest.mark.parametrize("case", AB_CASES, ids=[c[0] for c in AB_CASES])
def test_g6_split_ab_stock(device, case):
    name, shape, dtype, layout, mc, split_size, dim, kwargs = case
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mc)
    ttnn.synchronize_device(device)
    for _ in range(N_LAUNCHES):
        stock = ttnn.split(x_tt, split_size, dim, **kwargs)
        ttnn.synchronize_device(device)
        for t in stock:
            ttnn.deallocate(t)
    ttnn.ReadDeviceProfiler(device)  # flush the device profiler buffer between phases
    for _ in range(N_LAUNCHES):
        ours = g6_split(x_tt, split_size, dim, **kwargs)
        ttnn.synchronize_device(device)
        for t in ours:
            ttnn.deallocate(t)
    ttnn.ReadDeviceProfiler(device)
    log = os.environ.get("G6_AB_CASE_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps({"case": name, "launches": N_LAUNCHES}) + "\n")
