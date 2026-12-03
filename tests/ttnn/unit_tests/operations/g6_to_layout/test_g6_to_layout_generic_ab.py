# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B form for Refinement 7's generic_relayout (run under run_safe_pytest.sh --profile): g6_to_layout then stock
ttnn.to_layout on the same input, for call forms of ttnn's own unit tests that only generic_relayout takes.
The CSV's rows come in pairs: g6, stock. Without --profile it checks the two outputs are equal."""

import pytest
import torch

import ttnn
from ttnn.operations.g6_to_layout import g6_to_layout, select_plan

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _grid(x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))])


FORMS = [
    ("fp32_rm_to_tile", (1, 3, 128, 32), ttnn.float32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("int32_rm_to_tile", (1, 8, 1500, 64), ttnn.int32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("int32_tile_to_rm", (1, 8, 1504, 64), ttnn.int32, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("pad_bf16", (30, 62), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 1.5}),
    (
        "scg_512",
        (512, 512),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"sub_core_grids": ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(9, 8))])},
    ),
    (
        "width_tile_to_rm",
        (1, 1, 256, 32768),
        ttnn.bfloat16,
        TILE,
        lambda: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(3, 7), [256, 1024], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        RM,
        dict,
    ),
    (
        "nd_rm_to_tile",
        (4, 6, 32, 32),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 2, 32, 32]), _grid(5, 0))),
        TILE,
        dict,
    ),
]


@pytest.mark.parametrize("form", FORMS, ids=[f[0] for f in FORMS])
def test_ab_generic(device, form):
    _, shape, dtype, layout, in_memory, target, kwargs = form
    torch.manual_seed(0)
    x = torch.randint(-1000, 1000, shape, dtype=torch.int32) if dtype == ttnn.int32 else torch.randn(shape)
    tt_x = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=in_memory())
    assert select_plan(tt_x, target, **kwargs())["regime"] == "generic_relayout"
    g6 = g6_to_layout(tt_x, target, **kwargs())
    g6_host = ttnn.to_torch(g6)
    ttnn.deallocate(g6)
    stock = ttnn.to_layout(tt_x, target, **kwargs())
    assert torch.equal(g6_host, ttnn.to_torch(stock))
