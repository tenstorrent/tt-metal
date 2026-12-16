# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 BLOCK_SHARDED, ragged shards: the geometry classes the kernels branch on, out of place and in place, bf16,
weight / bias bf16 RM.

  * padded last core column (TILE: whole padding tiles skipped; RM: lanes masked after the column collapse);
  * padded last core row (TILE: valid tile rows only; RM: the partial tail tile row staged k-filled);
  * shards straddling images (a core holds two image segments: two statistic sets, the band root finalizes both);
  * groups straddling core columns (the statistic unit is the band's whole grid width, RowMajor mcast groups).
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    check_output,
    group_norm_plan,
    run_group_norm,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device

AXES = dict(
    dtype=ttnn.bfloat16,
    affine="gamma_beta",
    affine_dtype=ttnn.bfloat16,
    affine_layout=ttnn.ROW_MAJOR_LAYOUT,
)

CASES = [
    # TILE, padded last column (model shapes 8x8)
    pytest.param(((1, 1, 4096, 960), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_4096x960_8x8_padcol"),
    pytest.param(((1, 1, 1024, 1920), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_1024x1920_8x8_padcol"),
    pytest.param(((1, 1, 4096, 1152), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_4096x1152_8x8_padcol"),
    # padded last row
    pytest.param(((1, 1, 1024, 1280), 32, (8, 7)), ttnn.TILE_LAYOUT, id="tile_1024x1280_8x7_padrow"),
    pytest.param(((1, 1, 1024, 1280), 32, (8, 7)), ttnn.ROW_MAJOR_LAYOUT, id="rm_1024x1280_8x7_padrow"),
    pytest.param(((1, 1, 4096, 320), 32, (8, 7)), ttnn.ROW_MAJOR_LAYOUT, id="rm_4096x320_8x7_k4_padrow"),
    # shards straddling images
    pytest.param(((2, 1, 256, 1280), 32, (8, 3)), ttnn.TILE_LAYOUT, id="tile_2x256x1280_8x3_straddle"),
    pytest.param(((2, 1, 256, 1280), 32, (8, 3)), ttnn.ROW_MAJOR_LAYOUT, id="rm_2x256x1280_8x3_straddle"),
    # groups straddling core columns
    pytest.param(((1, 1, 1024, 1280), 32, (7, 8)), ttnn.TILE_LAYOUT, id="tile_1024x1280_7x8_grpcol"),
    pytest.param(((1, 1, 1024, 1280), 32, (7, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_1024x1280_7x8_grpcol"),
    pytest.param(((1, 1, 4096, 640), 32, (6, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_4096x640_6x8_padcol"),
]


@pytest.mark.parametrize("inputs, layout", CASES)
def test_ragged_oop(device, inputs, layout):
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, inplace=False, **AXES)


@pytest.mark.parametrize("inputs, layout", CASES)
def test_ragged_inplace(device, inputs, layout):
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, inplace=True, **AXES)


@pytest.mark.parametrize("last_core_rows", [2144, 2048], ids=["short_ragged_chunk", "short_whole_chunks"])
def test_rm_streaming_short_last_core(device, last_core_rows):
    """ROW_MAJOR height-sharded in place, streamed in 8-tile-row chunks, with a last core shorter than the shard:
    2144 rows (67 tile rows) end in a 3-row chunk, 2048 rows end on a chunk boundary but re-read chunks a full core
    would not. The writer drains whole chunks, so the short chunk must still publish a full chunk of credits."""
    C, G, shard_rows, n_cores = 128, 8, 4096, 4
    HW = shard_rows * (n_cores - 1) + last_core_rows
    torch.manual_seed(0)
    x = torch.randn(1, 1, HW, C).bfloat16()
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cores - 1, 0))})
    spec = ttnn.ShardSpec(grid, (shard_rows, C), ttnn.ShardOrientation.ROW_MAJOR)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    plan = group_norm_plan(tt_x, G, epsilon=EPS, inplace=True)
    assert not plan["ops_path"] and plan["stream"] and plan["h"] == 8, plan
    out = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=True)
    expected = torch_group_norm(x, G, eps=EPS)
    check_output(
        out,
        expected,
        shape=(1, 1, HW, C),
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.ROW_MAJOR_LAYOUT,
        tolerance=TOLERANCES[ttnn.bfloat16],
    )
