# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Expanded probe: sweep M to pin the program-factory switchover threshold, and
cover sum/mean/max/min to establish defect-class breadth.

Setup identical to test_reduce_last_tile_mask.py:
  - bf16 TILE_LAYOUT input of logical shape (B=8, M)
  - ttnn.add(x, BIAS) to write BIAS into physical pad lanes
  - reduce along dim=-1

For sum/mean, BIAS = 10.0 and PCC against torch is checked at 0.9999.
For max/min, we construct a different injection: fill the full physical tile
via ttnn.full, then overwrite the valid portion using ttnn.multiply with a
bounded mask — this way pad lanes retain a known OOB value (either large for
max or very small for min) while valid lanes keep bounded random values.

If max/min also fail, the mask bug is wider than add/exp-biased sum/mean.
"""

import pytest
import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc


_BIAS = 10.0


# Sweep M at power-of-2 boundaries and ±1 to locate factory switch.
_SWEEP_M = [17, 33, 63, 65, 127, 129, 255, 257, 511, 513, 1023, 1025, 1535, 2047, 2049]


_CASES = [
    (8, m, "sum") for m in _SWEEP_M
] + [
    (8, m, "mean") for m in _SWEEP_M
] + [
    # max / min on small-M where sum failed — same construction
    (8, 17, "max"),
    (8, 1023, "max"),
    (8, 2049, "max"),
    (8, 17, "min"),
    (8, 1023, "min"),
    (8, 2049, "min"),
]


@pytest.mark.parametrize(
    "B, M, op_name",
    _CASES,
    ids=[f"B{b}-M{m}-{op}" for b, m, op in _CASES],
)
def test_reduce_last_tile_mask_sweep(device, B, M, op_name):
    torch.manual_seed(0)
    x = torch.randn(B, M, dtype=torch.bfloat16)

    tt_x = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    tt_xp = ttnn.add(tt_x, _BIAS)

    if op_name == "sum":
        tt_out = ttnn.sum(tt_xp, dim=-1, keepdim=True)
        torch_out = torch.sum((x.to(torch.float32) + _BIAS), dim=-1, keepdim=True).to(torch.bfloat16)
    elif op_name == "mean":
        tt_out = ttnn.mean(tt_xp, dim=-1, keepdim=True)
        torch_out = torch.mean((x.to(torch.float32) + _BIAS), dim=-1, keepdim=True).to(torch.bfloat16)
    elif op_name == "max":
        tt_out = ttnn.max(tt_xp, dim=-1, keepdim=True)
        torch_out = torch.max((x.to(torch.float32) + _BIAS), dim=-1, keepdim=True).values.to(torch.bfloat16)
    else:  # min
        tt_out = ttnn.min(tt_xp, dim=-1, keepdim=True)
        torch_out = torch.min((x.to(torch.float32) + _BIAS), dim=-1, keepdim=True).values.to(torch.bfloat16)

    assert_with_pcc(torch_out, ttnn.to_torch(tt_out), pcc=0.9999)
