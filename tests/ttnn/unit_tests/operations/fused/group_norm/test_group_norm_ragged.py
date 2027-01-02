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


SHORT_LAST_CORE = [
    # (memory layout, grid (x, y), C, shard rows, last core rows, inplace)
    pytest.param("HS", (4, 1), 128, 4096, 2144, True, id="short_ragged_chunk"),
    pytest.param("HS", (4, 1), 128, 4096, 2048, True, id="short_whole_chunks"),
    pytest.param("HS", (4, 1), 128, 4096, 512, True, id="short_fully_resident"),
    pytest.param("HS", (4, 1), 128, 2048, 1056, False, id="oop_short_ragged_chunk"),
    pytest.param("HS", (4, 1), 128, 2048, 1024, False, id="oop_short_whole_chunks"),
    pytest.param("BS", (2, 4), 256, 4096, 2048, True, id="block_short_whole_chunks"),
    pytest.param("BS", (2, 4), 256, 2048, 1024, False, id="block_oop_short_whole_chunks"),
]


@pytest.mark.parametrize("kind, grid, C, shard_rows, last_core_rows, inplace", SHORT_LAST_CORE)
def test_rm_streaming_short_last_core(device, kind, grid, C, shard_rows, last_core_rows, inplace):
    """ROW_MAJOR sharded, streamed in 8-tile-row chunks (partial residency), with a last core row shorter than the
    shard. The shard-backed input / output buffers span the whole shard, so the short core's pass-2 re-reads must
    wrap past the shard rows it does not hold; a ragged last chunk still publishes a full chunk of credits.
    The input is offset (3 randn + 5) so that an untouched row cannot pass as normalized."""
    G = 8
    row_cores = grid[0] * grid[1] if kind == "HS" else grid[1]
    HW = shard_rows * (row_cores - 1) + last_core_rows
    torch.manual_seed(0)
    x = (3 * torch.randn(1, 1, HW, C) + 5).bfloat16()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))})
    if kind == "HS":
        spec = ttnn.ShardSpec(cores, (shard_rows, C), ttnn.ShardOrientation.ROW_MAJOR)
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    else:
        spec = ttnn.ShardSpec(cores, (shard_rows, C // grid[0]), ttnn.ShardOrientation.ROW_MAJOR)
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    plan = group_norm_plan(tt_x, G, epsilon=EPS, inplace=inplace)
    assert not plan["ops_path"] and plan["stream"] and plan["h"] == 8, plan
    out = ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=inplace)
    expected = torch_group_norm(x, G, eps=EPS)
    untouched = (ttnn.to_torch(out) == x).all(dim=-1).flatten().nonzero().flatten()
    assert untouched.numel() == 0, f"{untouched.numel()} rows equal the input, first {untouched[:4].tolist()}"
    check_output(
        out,
        expected,
        shape=(1, 1, HW, C),
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.ROW_MAJOR_LAYOUT,
        tolerance=TOLERANCES[ttnn.bfloat16],
    )
