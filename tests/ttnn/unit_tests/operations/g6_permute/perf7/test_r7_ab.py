# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7 A/B: g6_permute against stock ttnn.permute on the same input.

    scripts/run_safe_pytest.sh tests/.../perf7/test_r7_ab.py -s

prints one R7_AB line per case: synchronized wall-clock per call (median of 5, after a warm-up call that
also compiles), g6 then stock. Indicative only: this build has no Tracy tools and the in-process device
profiler throws (zone hash collision), so device kernel time could not be read in Refinement 7. On the
large generic cases the device time dominates the per-call host cost (~tens of us)."""

import statistics
import time

import pytest
import torch
import ttnn

from ttnn.operations.g6_permute import g6_permute

T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
CASES = [
    # production cells (golden INPUTS)
    ((1, 1, 16, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 16, 1, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 6, 16, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 16, 6, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 1, 8, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 8, 1, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 6, 8, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 8, 6, 64), (0, 2, 1, 3), ttnn.bfloat16, T, DRAM),
    ((1, 32, 64, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, RM, DRAM),
    ((1, 64, 128, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, RM, DRAM),
    ((1, 128, 256, 32), (0, 3, 1, 2), ttnn.bfloat16, RM, L1),
    ((1, 128, 256, 32), (0, 3, 1, 2), ttnn.bfloat8_b, T, L1),
    # generic regimes (ttnn unit-test forms)
    ((32, 32, 64, 64), (1, 0, 2, 3), ttnn.int32, T, DRAM),
    ((32, 32, 64, 64), (0, 1, 3, 2), ttnn.int32, T, DRAM),
    ((32, 32, 64, 64), (0, 2, 1, 3), ttnn.int32, T, DRAM),
    ((96, 96, 96, 96), (2, 3, 0, 1), ttnn.bfloat16, T, DRAM),
    ((10, 10, 10, 100, 100), (2, 1, 0, 4, 3), ttnn.float32, T, DRAM),
    ((1, 6, 256, 20, 50), (4, 0, 3, 2, 1), ttnn.float32, RM, DRAM),
    ((1, 1370, 1, 3, 1280), (0, 3, 2, 1, 4), ttnn.bfloat16, RM, DRAM),
    ((16, 8, 224, 224), (0, 2, 3, 1), ttnn.bfloat16, RM, DRAM),
]


@pytest.mark.parametrize("shape, dims, dtype, layout, mc", CASES, ids=[f"{i}" for i in range(len(CASES))])
def test_ab(device, shape, dims, dtype, layout, mc):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.rand(shape), dtype=dtype, layout=layout, device=device, memory_config=mc)
    us = []
    for op in (g6_permute, ttnn.permute):
        ttnn.deallocate(op(x, dims))
        ttnn.synchronize_device(device)
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = op(x, dims)
            ttnn.synchronize_device(device)
            samples.append((time.perf_counter() - t0) * 1e6)
            ttnn.deallocate(out)
        us.append(statistics.median(samples))
    print(f"\nR7_AB {shape} {dims} {dtype} {layout} g6_us={us[0]:.1f} stock_us={us[1]:.1f} ratio={us[0] / us[1]:.2f}")
