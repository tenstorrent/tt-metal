# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The residual-sum arguments `memory_config=ttnn.DRAM_MEMORY_CONFIG` and `dtype=ttnn.bfloat16`.

The result goes where `memory_config` says, whatever the operands' placement. An L1 pair written to DRAM is the
case worth pinning: with the result in L1 the program would run at the L1 thread plan, and with it in DRAM it
falls to (1,1,1), so the placement of the output changes the program. The shape is large enough that an all-L1
call picks the larger plan. `dtype` gives the result's dtype.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add_program_artifacts import (
    L1_THREAD_PLAN,
    THREAD_PLAN,
    core_set_for,
    split_tiles,
    thread_plan_for,
    tile_pages,
)


@pytest.mark.parametrize("operands_in", ["L1", "DRAM"])
@pytest.mark.parametrize("dtype", [None, ttnn.bfloat16])
def test_result_into_dram(device, operands_in, dtype):
    shape = (1, 1, 2048, 256)
    config = ttnn.L1_MEMORY_CONFIG if operands_in == "L1" else ttnn.DRAM_MEMORY_CONFIG
    torch.manual_seed(1)
    ta, tb = torch.randn(shape, dtype=torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)
    a, b = (
        ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        for t in (ta, tb)
    )
    out = add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=dtype)

    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert list(out.shape) == list(shape)
    # A result in DRAM keeps the (1,1,1) plan even beside L1 operands.
    _, counts, _ = split_tiles(core_set_for(device), tile_pages(out.shape))
    busiest = max(counts.values())
    assert thread_plan_for((a, b, out), busiest) == THREAD_PLAN
    if operands_in == "L1":
        # ... where the same call into L1 would take the L1 plan.
        assert thread_plan_for((a, b, a), busiest) == L1_THREAD_PLAN
    expected = (ta.float() + tb.float()).to(torch.bfloat16).float()
    got = ttnn.to_torch(out).float()
    # within one bfloat16 ULP
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), f"max diff {(got - expected).abs().max()}"
