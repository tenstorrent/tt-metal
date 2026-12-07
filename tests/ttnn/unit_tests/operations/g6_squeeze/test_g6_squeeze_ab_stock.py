# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 A/B: device kernel time of g6_squeeze vs stock ttnn.squeeze on calls where stock
launches a program (run under scripts/run_safe_pytest.sh --profile --no-py-zones, then
tests/ttnn/unit_tests/operations/g6_squeeze/ab_stock_parse.py <csv>). Per case: N_LAUNCH stock
launches, then N_LAUNCH op launches, same input, same session; the output is checked bit-exact
against stock once. Select cases with G6_AB_CASES=name,name."""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze

T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
N_LAUNCH = 11
CASES = {
    "tile_rows_2048x1x1024": ((2048, 1, 1024), 1, T, ttnn.bfloat16),
    "tile_rows_32x1x64": ((32, 1, 64), 1, T, ttnn.bfloat16),
    "tile_rows_256x1x4096_f32": ((256, 1, 4096), 1, T, ttnn.float32),
    "tile_col_1x4096x1": ((1, 4096, 1), 2, T, ttnn.bfloat16),
    "tile_col_1x64x1": ((1, 64, 1), 2, T, ttnn.bfloat16),
    "tile_col_2x64x1": ((2, 64, 1), 2, T, ttnn.bfloat16),
    "tile_col_64x2048x1": ((64, 2048, 1), 2, T, ttnn.bfloat16),
    "tile_col_1x2x1x3x1x1_none": ((1, 2, 1, 3, 1, 1), None, T, ttnn.bfloat16),
    "tile_col_2x64x1_bf8b": ((2, 64, 1), 2, T, ttnn.bfloat8_b),
    "tile_col_8x4096x1_bf8b": ((8, 4096, 1), 2, T, ttnn.bfloat8_b),
    "rm_1x32768x1": ((1, 32768, 1), 2, R, ttnn.bfloat16),
    "rm_64x1": ((64, 1), 1, R, ttnn.bfloat16),
    "rm_1x1x1x1x4096x1_none": ((1, 1, 1, 1, 4096, 1), None, R, ttnn.bfloat16),
    "rm_512x64x1_f32": ((512, 64, 1), 2, R, ttnn.float32),
}
_SEL = os.environ.get("G6_AB_CASES")
_IDS = _SEL.split(",") if _SEL else list(CASES)


@pytest.mark.parametrize("case", _IDS)
def test_ab_stock(device, case):
    shape, dim, layout, dtype = CASES[case]
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=layout, device=device)
    call = (lambda f: f(x)) if dim is None else (lambda f: f(x, dim))
    ref = call(ttnn.squeeze)
    assert ref.buffer_address() != x.buffer_address(), "stock answered with a view: not an A/B case"
    got = call(g6_squeeze)
    assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(ref))
    ttnn.deallocate(ref)
    ttnn.deallocate(got)
    for f in (ttnn.squeeze, g6_squeeze):
        for _ in range(N_LAUNCH):
            ttnn.deallocate(call(f))
        ttnn.synchronize_device(device)
