# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf bench for g6_arange (Perf 1). Only cells of > 32 tiles are measured.

Each case: launch the op LAUNCHES times (fresh process cache; launch 1 compiles), check the last
result bit-exact against torch.arange. Read `DEVICE KERNEL DURATION [ns]` from the profiler ops CSV
(run under scripts/run_safe_pytest.sh --profile --no-py-zones). Select cases with G6_BENCH_CASES=<id>[,<id>] (the tracy wrapper splits -k on spaces).
"""
import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_arange import g6_arange

LAUNCHES = int(os.environ.get("G6_BENCH_LAUNCHES", "3"))

# id: (start, end, step, dtype, layout)   tiles = ceil(N/32) (rank-1, last two dims [1, N] -> 32 x ceil32(N))
CASES = {
    "f32tile_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.TILE_LAYOUT),  # 32768 tiles, FOCUS
    "f32tile_64k": (0, 1 << 16, 1, ttnn.float32, ttnn.TILE_LAYOUT),  # 2048 tiles
    "f32tile_4k": (0, 4096, 1, ttnn.float32, ttnn.TILE_LAYOUT),  # 128 tiles
    "f32tile_big": (-(1 << 30), 1 << 30, 2048, ttnn.float32, ttnn.TILE_LAYOUT),  # 1M elems, |v| > 2^24 (rounding path)
    "f32rm_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_64k": (7, 7 + 3 * (1 << 16), 3, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32tile_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.TILE_LAYOUT),
}


def _ref(start, end, step, dtype):
    r = torch.arange(start, end, step, dtype=torch.int64)
    return r.to(torch.float32) if dtype == ttnn.float32 else r


_SEL = [c for c in os.environ.get("G6_BENCH_CASES", "").split(",") if c] or list(CASES)


@pytest.mark.parametrize("case", _SEL)
def test_bench(device, case):
    start, end, step, dtype, layout = CASES[case]
    out = None
    for _ in range(LAUNCHES):
        if out is not None:
            ttnn.deallocate(out)
        out = g6_arange(start, end, step, dtype=dtype, layout=layout, device=device)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT) if layout == ttnn.TILE_LAYOUT else out).reshape(-1)
    ref = _ref(start, end, step, dtype)
    if dtype == ttnn.float32:
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), case
    else:
        assert torch.equal(got.to(torch.int64) & 0xFFFFFFFF, ref), case
