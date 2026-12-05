# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""f32_incremental_encode bake-off: each (case, variant) launched once (fresh cache -> one
profiled launch after compile is not needed: device kernel time has no warm-up), checked bit-exact
vs torch.arange(int64).to(float32). Select with G6_CASES=a,b and G6_VARIANTS=x,y (tracy wrapper
splits -k on spaces). Read DEVICE KERNEL DURATION [ns] from the ops CSV (one row per test, in order).
"""
import os

import pytest

torch = __import__("torch")  # bench-only; keeps the no-global-torch-import hook green
import ttnn

from ttnn.operations.g6_arange.perf_experiments.f32_incremental_encode.bench_pd import VARIANTS, arange_variant

T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
CASES = {
    "f32tile_1m": (0, 1 << 20, 1, T),  # FOCUS
    "f32tile_64k": (0, 1 << 16, 1, T),
    "f32tile_big": (-(1 << 30), 1 << 30, 2048, T),  # |v| > 2^24, exact multiples of ulp
    "f32rm_1m": (0, 1 << 20, 1, RM),
    # correctness-only / extra regimes
    "f32tile_neg": (1 << 19, -(1 << 19), -3, T),  # negative step, crosses zero
    "f32tile_round": (1, 1 + (1 << 20) * ((1 << 25) + 3), (1 << 25) + 3, T),  # every value needs RNE
    "f32tile_mixed": (-(1 << 26) - 5, (1 << 26), 129, T),  # some units exact, many need rounding
    "f32tile_ties": ((1 << 24) - 64, (1 << 24) + 4032, 1, T),  # crosses 2^24, RNE ties
    "f32rm_odd": (-1000003, 1000003, 7, RM),  # non-multiple-of-32 N, padding unit
    "f32tile_int64": (-(1 << 61), (1 << 61), (1 << 42) + 1, T),  # near int64 edges
    "f32tile_bigstep": (-(1 << 40), (1 << 40), 1 << 31, T),  # exact huge values, step 2^31
}
_C = [c for c in os.environ.get("G6_CASES", "").split(",") if c] or list(CASES)
_V = [v for v in os.environ.get("G6_VARIANTS", "").split(",") if v] or list(VARIANTS)


@pytest.mark.parametrize("variant", _V)
@pytest.mark.parametrize("case", _C)
def test_bench(device, case, variant):
    start, end, step, layout = CASES[case]
    out = arange_variant(start, end, step, dtype=ttnn.float32, layout=layout, device=device, variant=variant)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(ttnn.to_layout(out, RM) if layout == T else out).reshape(-1)
    ref = torch.arange(start, end, step, dtype=torch.int64).to(torch.float32)
    gi, ri = got.view(torch.int32), ref.view(torch.int32)
    bad = (gi != ri).nonzero()
    assert bad.numel() == 0, f"{case}/{variant}: {bad.numel()} mismatches, first idx {bad[:4].flatten().tolist()}"
