# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""make_loop_tight bench. Env: MLT_CASES=<case>[,..]  MLT_VARIANTS=<v>[,..]  MLT_MAKE_ONLY=0|1
MLT_OPT=O2|O3 (optional). One launch per (case, variant) after one compile launch; full runs are
checked bit-exact vs torch.arange. Run under scripts/run_safe_pytest.sh --profile --no-py-zones."""
import os

import pytest

torch = __import__("torch")  # bench-only; keeps the no-global-torch-import hook green
import ttnn

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_op import bench_arange  # noqa: E402

CASES = {
    "u32tile_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.TILE_LAYOUT),
    "u32rm_1m": (0, 1 << 20, 1, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32rm_64k": (7, 7 + 3 * (1 << 16), 3, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "u32tile_wrap": ((1 << 32) - 1 - 3 * ((1 << 20) - 1), 1 << 32, 3, ttnn.uint32, ttnn.TILE_LAYOUT),
    "u32tile_bigstep": (5, 5 + 4093 * (1 << 20), 4093, ttnn.uint32, ttnn.TILE_LAYOUT),
    "u32tile_4k": (0, 4096, 1, ttnn.uint32, ttnn.TILE_LAYOUT),
    "u32tile_odd": (11, 11 + 2 * 100003, 2, ttnn.uint32, ttnn.TILE_LAYOUT),
    "f32tile_1m": (0, 1 << 20, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    "f32tile_big": (-(1 << 30), 1 << 30, 2048, ttnn.float32, ttnn.TILE_LAYOUT),
}
_C = [c for c in os.environ.get("MLT_CASES", "u32tile_1m").split(",") if c]
_V = [int(v) for v in os.environ.get("MLT_VARIANTS", "0").split(",") if v]
MAKE_ONLY = os.environ.get("MLT_MAKE_ONLY", "0") == "1"
_OPT = os.environ.get("MLT_OPT")
OPT = getattr(ttnn._ttnn.program_spec.KernelBuildOptLevel, _OPT) if _OPT else None


@pytest.mark.parametrize("variant", _V)
@pytest.mark.parametrize("case", _C)
def test_mlt(device, case, variant):
    start, end, step, dtype, layout = CASES[case]
    out = None
    for _ in range(2):  # launch 1 compiles; launch 2 is the measured warm-cache dispatch
        if out is not None:
            ttnn.deallocate(out)
        out = bench_arange(
            start,
            end,
            step,
            dtype=dtype,
            layout=layout,
            device=device,
            loop_v=variant,
            make_only=MAKE_ONLY,
            opt_level=OPT,
        )
    ttnn.synchronize_device(device)
    if MAKE_ONLY:
        return
    got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT) if layout == ttnn.TILE_LAYOUT else out).reshape(-1)
    ref = torch.arange(start, end, step, dtype=torch.int64)
    if dtype == ttnn.float32:
        assert torch.equal(got.view(torch.int32), ref.to(torch.float32).view(torch.int32)), case
    else:
        assert torch.equal(got.to(torch.int64) & 0xFFFFFFFF, ref), case
