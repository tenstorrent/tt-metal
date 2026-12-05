# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""split_dm_riscs bench. G6_SPLIT_RUNS=case:variant[,case:variant...] (order preserved; one launch each,
so the k-th GenericOp row of the ops CSV is the k-th entry). Bit-exact vs torch.arange."""
import os
import sys

import pytest

torch = __import__("torch")  # bench-only; keeps the no-global-torch-import hook green
import ttnn

sys.path.insert(0, os.path.dirname(__file__))
from arange_split import arange  # noqa: E402

CASES = {
    "f32tile_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_64k": (0, 1 << 16, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_4k": (0, 4096, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_big": (-(1 << 30), 1 << 30, 2048, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_odd": (5, 5 + 7 * 1001, 7, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32rm_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    "f32rm_odd": (-3, -3 + 5 * 3333, 5, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_64k": (7, 7 + 3 * (1 << 16), 3, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32tile_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.TILE_LAYOUT),
}

RUNS = [r for r in os.environ.get("G6_SPLIT_RUNS", "f32tile_1m:base,f32tile_1m:contig").split(",") if r]


def _ref(start, end, step, dtype):
    r = torch.arange(start, end, step, dtype=torch.int64)
    return r.to(torch.float32) if dtype == ttnn.float32 else r


@pytest.mark.parametrize("run", RUNS)
def test_split(device, run):
    case, variant = run.split(":")
    start, end, step, dtype, layout = CASES[case]
    out = arange(start, end, step, dtype=dtype, layout=layout, device=device, variant=variant)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT) if layout == ttnn.TILE_LAYOUT else out).reshape(-1)
    ref = _ref(start, end, step, dtype)
    if dtype == ttnn.float32:
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), run
    else:
        assert torch.equal(got.to(torch.int64) & 0xFFFFFFFF, ref), run
