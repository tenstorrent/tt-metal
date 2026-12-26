# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Probe: ttnn.var / ttnn.std inherit the last-tile mask defect from ttnn.mean.

`ttnn.var(x) = ttnn.mean((x - ttnn.mean(x))**2)` — the implementation chains
TWO reductions through the same `fill_implicit_tile_padding` guard at
`generic_reductions.cpp:621-627`. Our existing probe in
`test_reduce_w_axis_last_tile_mask.py` / `test_reduce_h_axis_last_tile_mask.py`
shows mean fails on non-tile-aligned reduce dims when preceded by an
elementwise op. Variance should fail DOUBLY — both the inner `mean(x)` and the
outer `mean((x - mu)**2)` have pad lanes polluted by the preceding `ttnn.add`
and `ttnn.subtract` operations.

Same injection shape as the W-axis / H-axis probes: `ttnn.add(x, BIAS)` writes
BIAS into every physical lane including pad, then `ttnn.var` / `ttnn.std` on a
non-tile-aligned dim reads those pad lanes as valid.

Companion to PR #69246.
"""

import pytest
import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc


_BIAS = 10.0

_CASES = [
    # (B, M, op_name, reduce_dim)
    (8, 17, "var", -1),
    (8, 1023, "var", -1),
    (8, 2049, "var", -1),
    (8, 17, "std", -1),
    (8, 1023, "std", -1),
    # H-axis flavors (Whisper-adjacent shape)
    (17, 128, "var", 0),
    (1500, 128, "var", 0),
    (17, 128, "std", 0),
    (1500, 128, "std", 0),
]


@pytest.mark.parametrize(
    "B, M, op_name, reduce_dim",
    _CASES,
    ids=[f"B{b}-M{m}-{op}-d{d}" for b, m, op, d in _CASES],
)
def test_reduce_var_std_last_tile_mask(device, B, M, op_name, reduce_dim):
    torch.manual_seed(0)
    x = torch.randn(B, M, dtype=torch.bfloat16)

    tt_x = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    tt_xp = ttnn.add(tt_x, _BIAS)

    if op_name == "var":
        tt_out = ttnn.var(tt_xp, dim=reduce_dim, keepdim=True)
        torch_out = torch.var(
            (x.to(torch.float32) + _BIAS), dim=reduce_dim, keepdim=True, unbiased=False
        ).to(torch.bfloat16)
    else:  # std
        tt_out = ttnn.std(tt_xp, dim=reduce_dim, keepdim=True)
        torch_out = torch.std(
            (x.to(torch.float32) + _BIAS), dim=reduce_dim, keepdim=True, unbiased=False
        ).to(torch.bfloat16)

    assert_with_pcc(torch_out, ttnn.to_torch(tt_out), pcc=0.9999)
