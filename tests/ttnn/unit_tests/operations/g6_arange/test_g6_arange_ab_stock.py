# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""A/B device-kernel-time bench: g6_arange vs stock ttnn.arange (Refinement 2).

Run under `scripts/run_safe_pytest.sh --profile --no-py-zones`; each case emits a tracy signpost
`ab:<case>:<route>` before LAUNCHES launches of one route. Parse with
`python tests/ttnn/unit_tests/operations/g6_arange/ab_parse.py <ops_perf_results.csv>`.
G6_AB_ROUTES=stock,g6 selects routes; G6_AB_CASES=<id>[,<id>] selects cases.
"""
import os

import pytest
import ttnn

from ttnn.operations.g6_arange import g6_arange

try:
    from tracy import signpost
except Exception:  # noqa: BLE001

    def signpost(*_a, **_k):
        pass


LAUNCHES = int(os.environ.get("G6_AB_LAUNCHES", "11"))
BF, F32, U16, U32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32, ttnn.int32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# id: (args, kwargs without device)
CASES = {
    "bf16rm_96": ((4, 100, 1), {}),
    "bf16tile_96": ((4, 100, 1), {"layout": TILE}),
    "bf16rm_1k": ((0, 1000), {}),
    "f32tile_64": ((0, 64), {"dtype": F32, "layout": TILE}),
    "u32rm_1": ((3, 32, 32), {"dtype": U32}),
    "u32rm_32": ((0, 32), {"dtype": U32}),
    "bf16rm_64k": ((0, 1 << 16), {}),
    "bf16tile_64k": ((0, 1 << 16), {"layout": TILE}),
    "bf16rm_1m": ((0, 1 << 20), {}),
    "bf16tile_1m": ((0, 1 << 20), {"layout": TILE}),
    "f32tile_1m": ((0, 1 << 20), {"dtype": F32, "layout": TILE}),
    "f32rm_1m": ((0, 1 << 20), {"dtype": F32}),
    "u32tile_1m": ((0, 1 << 20), {"dtype": U32, "layout": TILE}),
    "u32rm_1m": ((0, 1 << 20), {"dtype": U32}),
    "i32rm_1m": ((-(1 << 19), 1 << 19), {"dtype": I32}),
    "u16rm_1m": ((0, 1 << 20), {"dtype": U16}),
    "u16tile_1m": ((0, 1 << 20), {"dtype": U16, "layout": TILE}),
    "bf16rm_l1_64k": ((0, 1 << 16), {"memory_config": ttnn.L1_MEMORY_CONFIG}),
    "f32tile_big": ((-(1 << 30), 1 << 30, 2048), {"dtype": F32, "layout": TILE}),
    "bf16tile_big": ((-(1 << 30), 1 << 30, 2048), {"layout": TILE}),
}

_SEL = [c for c in os.environ.get("G6_AB_CASES", "").split(",") if c] or list(CASES)
_ROUTES = [r for r in os.environ.get("G6_AB_ROUTES", "stock,g6").split(",") if r]


@pytest.mark.parametrize("case", _SEL)
def test_ab(device, case):
    args, kwargs = CASES[case]
    for route in _ROUTES:
        fn = ttnn.arange if route == "stock" else g6_arange
        fn(*args, device=device, **kwargs)  # compile / warm the cache outside the window
        ttnn.synchronize_device(device)
        signpost(f"ab:{case}:{route}")
        for _ in range(LAUNCHES):
            out = fn(*args, device=device, **kwargs)
            ttnn.deallocate(out)
        ttnn.synchronize_device(device)
    signpost("ab:end")
