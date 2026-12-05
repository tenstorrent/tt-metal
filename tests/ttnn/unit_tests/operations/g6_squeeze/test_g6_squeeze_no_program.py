# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf 1 plan "view": a call launches no program and returns the input's own device buffer.

Spec "## Programs and storage": under the storage condition the returned tensor holds the input's
device buffer under shape e (no allocation, no value moved), the input stays valid and unchanged.
Repeat calls on fresh inputs stay bit-exact (nothing is cached across calls; BB-07 holds trivially).
Production shapes only (BB-22).
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import PLAN, g6_squeeze

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT

CASES = [
    ((1, 1, 32, 2560), 0, TILE),  # c18
    ((1, 32, 2560), 0, TILE),  # c19 (rank 3 -> 2)
    ((1, 1, 66, 128, 32), 0, RM),  # c6
    ((1, 1, 131072), 1, RM),  # c17 (the only dim-1 case)
]


def test_g6_squeeze_plan_is_view():
    assert PLAN == "view"


@pytest.mark.parametrize("shape,dim,layout", CASES)
def test_g6_squeeze_returns_input_buffer(device, shape, dim, layout):
    for seed in (0, 1):  # a repeat call on a fresh input (new address) stays exact
        torch.manual_seed(seed)
        t = torch.randn(shape).to(torch.bfloat16)
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = g6_squeeze(x, dim)
        e = torch.squeeze(t, dim)
        assert out.buffer_address() == x.buffer_address(), "output must hold the input's device buffer"
        assert tuple(out.shape) == tuple(e.shape)
        assert tuple(out.padded_shape) == tuple(e.shape)  # no production case has tile padding
        assert out.layout == layout and out.dtype == ttnn.bfloat16
        assert out.memory_config() == x.memory_config()
        assert torch.equal(ttnn.to_torch(out).view(torch.int16), e.contiguous().view(torch.int16))
        assert x.is_allocated() and tuple(x.shape) == shape
        assert torch.equal(ttnn.to_torch(x).view(torch.int16), t.view(torch.int16))
