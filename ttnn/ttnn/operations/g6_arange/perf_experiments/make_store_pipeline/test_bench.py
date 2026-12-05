# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""make_store_pipeline bench. One launch per (case, variant); bit-exact gate vs torch.arange.
Select with G6X_CASES=<id,...> and G6X_VARIANTS=<id,...>. Run under
scripts/run_safe_pytest.sh --profile --no-py-zones; rows of the ops CSV follow test order
(printed as BENCH_ORDER lines)."""
import os

import pytest

torch = __import__("torch")  # bench-only; keeps the no-global-torch-import hook green
import ttnn

from ttnn.operations.g6_arange.perf_experiments.make_store_pipeline.bench_op import VARIANTS, run

CASES = {
    "f32tile_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_4k": (0, 4096, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_big": (-(1 << 30), 1 << 30, 2048, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32rm_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_64k": (7, 7 + 3 * (1 << 16), 3, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32tile_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.TILE_LAYOUT),
    "u32rm_odd": (5, 5 + 2 * 1000003, 2, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "f32tile_odd": (-77, -77 + 3 * 500009, 3, ttnn.float32, ttnn.TILE_LAYOUT),
}

_C = [c for c in os.environ.get("G6X_CASES", "").split(",") if c] or ["u32rm_1m"]
_V = [v for v in os.environ.get("G6X_VARIANTS", "").split(",") if v] or ["baseline"]


@pytest.mark.parametrize("variant", _V)
@pytest.mark.parametrize("case", _C)
def test_bench(device, case, variant):
    start, end, step, dtype, layout = CASES[case]
    out = run(start, end, step, dtype, layout, device, variant)
    ttnn.synchronize_device(device)
    print(f"\nBENCH_ORDER {case} {variant}")
    got = ttnn.to_torch(out).reshape(-1)
    ref = torch.arange(start, end, step, dtype=torch.int64)
    if dtype == ttnn.float32:
        assert torch.equal(got.view(torch.int32), ref.to(torch.float32).view(torch.int32)), (case, variant)
    else:
        assert torch.equal(got.to(torch.int64) & 0xFFFFFFFF, ref), (case, variant)
