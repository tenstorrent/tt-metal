# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B bench against stock ttnn.interleaved_to_sharded. Measurement only: run under
`scripts/run_safe_pytest.sh --profile --no-py-zones`. Each test makes REPEATS stock calls, then
REPEATS g6 calls, on the same input: the CSV rows alternate per test between the stock device
operation and GenericOp, in parametrize order. Values are checked equal once (not timed)."""

from __future__ import annotations

import copy

import pytest
import torch
import ttnn

from eval.golden_tests.gen_interleaved_to_sharded.feature_spec import FLUX_57, FLUX_58
from eval.golden_tests.gen_interleaved_to_sharded.helpers import build_memory_config
from ttnn.operations.gen_interleaved_to_sharded import gen_interleaved_to_sharded

REPEATS = 5

_P1_640 = copy.deepcopy(FLUX_58)
_P1_640["out_memory"].update(grid=[[0, 0], [7, 0]], shard_shape=[32, 640])
_H33 = copy.deepcopy(FLUX_58)
_H33["shape"] = [33, 5120]
_H33["out_memory"]["shard_shape"] = [64, 160]


def _scenario_config(scenario, device):
    return build_memory_config(scenario["out_memory"], device)


def _grid(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


# name -> (shape, dtype, layout, input memory config, output memory config factory, output dtype)
CASES = {
    "flux58_p1": (
        FLUX_58["shape"],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: _scenario_config(FLUX_58, d),
        None,
    ),
    "flux57_p2": (
        FLUX_57["shape"],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: _scenario_config(FLUX_57, d),
        None,
    ),
    "p1_640": (
        FLUX_58["shape"],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: _scenario_config(_P1_640, d),
        None,
    ),
    "h33": (
        _H33["shape"],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: _scenario_config(_H33, d),
        None,
    ),
    # Gather path representatives (new in Refinement 3).
    "block_512_l1": (
        [1, 1, 512, 512],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(3, 3), [128, 128], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        None,
    ),
    "block_512_bf16_to_bfp8": (
        [1, 1, 512, 512],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(3, 3), [128, 128], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        ttnn.bfloat8_b,
    ),
    "rm_height_dram_416x64": (
        [1, 1, 416, 64],
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(_grid(3, 0), [128, 64], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        None,
    ),
    "rm_width_l1_1024x1024": (
        [1, 1, 1024, 1024],
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        lambda d: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(7, 0), [1024, 128], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        None,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_ab_stock(case, device):
    shape, dtype, layout, in_mc, out_mc, out_dtype = CASES[case]
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), dtype=dtype, layout=layout, device=device, memory_config=in_mc
    )
    mc = out_mc(device)
    for _ in range(REPEATS):
        stock = ttnn.interleaved_to_sharded(x, mc, out_dtype)
    for _ in range(REPEATS):
        ours = gen_interleaved_to_sharded(x, mc, out_dtype)
    assert torch.equal(ttnn.to_torch(stock), ttnn.to_torch(ours))
