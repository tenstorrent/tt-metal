# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import time

import torch
import ttnn
import pytest
from functools import partial

from tt_py_test_utils_common.utility_functions import is_slow_dispatch, torch_random
from tests.tt_eager.python_api_testing.sweep_tests.generation_funcs import gen_func_with_cast_tt
from tests.ttnn.utils_for_testing import assert_with_pcc


# The readers and writer branch on each operand's sharding separately (plus an "any operand interleaved" check), and the
# output config is inherited from whichever input is sharded. Each operand sharded alone, all sharded, and all inputs
# sharded with an interleaved output cover every pair of operands in every sharded/interleaved state.
WHERE_SHARDED = [
    (True, True, True, True),
    (True, True, True, False),
    (True, False, False, False),
    (False, True, False, False),
    (False, False, True, False),
    (False, False, False, True),
]
WHERE_INPUTS_SHARDED = [
    (True, True, True),
    (True, False, False),
    (False, True, False),
    (False, False, True),
]
LERP_SHARDED = [
    (True, True, True),
    (True, True, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
]


def torch_equal_nan(a, b):
    return torch.all((a == b) | (torch.isnan(a) & torch.isnan(b)))


@pytest.mark.parametrize(
    "shape, shard_strategy, shard_shape_row_major, shard_shape_col_major, core_grid",
    [
        # BLOCK sharding
        (
            (1, 1, 1024, 1024),
            ttnn.ShardStrategy.BLOCK,
            (1024 // 2, 1024 // 4),  # (512, 256)
            (1024 // 2, 1024 // 4),  # (512, 256) - same for COL_MAJOR
            ttnn.CoreGrid(y=2, x=4),
        ),
        # HEIGHT sharding
        (
            (1, 1, 256, 256),
            ttnn.ShardStrategy.HEIGHT,
            (256 // 4, 256),  # (64, 256)
            (256, 256 // 4),  # (256, 64) for COL_MAJOR
            ttnn.CoreGrid(y=4, x=1),
        ),
        # WIDTH sharding
        (
            (1, 1, 256, 256),
            ttnn.ShardStrategy.WIDTH,
            (256, 256 // 4),  # (256, 64)
            (256 // 4, 256),  # (64, 256) for COL_MAJOR
            ttnn.CoreGrid(y=1, x=4),
        ),
    ],
)
@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_no_bcast_with_sharding(
    device,
    shape,
    shard_strategy,
    shard_shape_row_major,
    shard_shape_col_major,
    core_grid,
    predicate_sharded,
    true_sharded,
    false_sharded,
    out_sharded,
    shard_orientation,
):
    torch.manual_seed(0)
    torch_predicate = torch.randint(0, 2, shape, dtype=torch.bfloat16)
    torch_true = torch.rand(shape, dtype=torch.bfloat16)
    torch_false = torch.rand(shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = shard_shape_row_major
    else:
        shard_shape = shard_shape_col_major

    sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=core_grid,
        strategy=shard_strategy,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, sharded_mem_config)

    if out_sharded:
        out_mem_config = sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_width_bcast_with_height_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]
    true_shape = (5, 7, 2 * 32, 1)  # width broadcast [5, 7, 64, 1]
    false_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]
    output_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (10 * 32, 4 * 32)  # [320, 128]
        true_shard_shape = (10 * 32, 32)  # [320, 32]
    else:
        shard_shape = (4 * 32, 10 * 32)  # [128, 320] for COL_MAJOR
        true_shard_shape = (32, 10 * 32)  # [32, 320] for COL_MAJOR

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_width_bcast_with_width_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]
    true_shape = (1, 1, 2 * 32, 1)  # width broadcast [1, 1, 64, 1]
    false_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]
    output_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (4 * 32, 10 * 32)  # [128, 320]
        true_shard_shape = (2 * 32, 32)  # [64, 32]
    else:
        shard_shape = (10 * 32, 4 * 32)  # [320, 128] for COL_MAJOR
        true_shard_shape = (32, 2 * 32)  # [32, 64] for COL_MAJOR

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=4),  # 4 cores: (0,0) to (0,3)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=1),  # 1 core: (0,0) to (0,0)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_height_bcast_with_height_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 4 * 32)  # height broadcast [1, 7, 1, 128]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (4 * 32, 4 * 32)  # [128, 128]
        true_shard_shape = (32, 4 * 32)  # [32, 128]
    else:
        shard_shape = (4 * 32, 4 * 32)  # [128, 128] for COL_MAJOR
        true_shard_shape = (4 * 32, 32)  # [128, 32] for COL_MAJOR

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("row_is_predicate", [False, True])
def test_where_ttt_row_bcast_with_padded_operands(device, row_is_predicate):
    predicate = torch.tensor([[1, 0], [0, 1]], dtype=torch.bfloat16)
    predicate = predicate.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1).repeat(2, 1, 1)
    value_true = torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 2, 2)
    value_true = value_true.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)
    value_false = -value_true
    if row_is_predicate:
        predicate = predicate[:, :1, :].contiguous()
    else:
        value_false = value_false[:, :1, :].contiguous()

    dram = ttnn.DRAM_MEMORY_CONFIG

    def to_device(tensor, padded_width):
        if tensor.shape[-2] == 1:
            return ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        tt_tensor = ttnn.from_torch(tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
        return ttnn.tilize_with_val_padding(tt_tensor, [2, 96, padded_width], 0.0, memory_config=dram)

    # Split eight tiles across three cores so a core starts midway through a row and crosses a channel boundary.
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))})
    result = ttnn.where(
        to_device(predicate, 96),
        to_device(value_true, 128),
        to_device(value_false, 96),
        memory_config=dram,
        sub_core_grids=grid,
    )
    expected = torch.where(predicate.bool(), value_true, value_false)
    torch.testing.assert_close(ttnn.to_torch(result), expected, atol=0, rtol=0)


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_height_bcast_with_width_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]
    true_shape = (1, 1, 1, 7 * 32)  # height broadcast [1, 1, 1, 224]
    false_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]
    output_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (4 * 32, 32)  # [128, 32]
        true_shard_shape = (32, 32)  # [32, 32]
    else:
        shard_shape = (32, 4 * 32)  # [32, 128] for COL_MAJOR
        true_shard_shape = (32, 32)  # [32, 32] for COL_MAJOR

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_width_bcast_with_block_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 32 * 2, 1)  # width broadcast [1, 7, 64, 1]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 32 * 2, 32)  # [128, 32]
        true_shard_shape = (32 * 2, 32)  # [64, 32]
        block_core_range = ttnn.CoreRange((0, 0), (3, 6))  # 4 rows, 7 columns
        true_core_range = ttnn.CoreRange((0, 0), (0, 6))  # 1 row, 7 columns
    else:
        shard_shape = (32, 2 * 32 * 2)  # [32, 128] for COL_MAJOR
        true_shard_shape = (32, 32 * 2)  # [32, 64] for COL_MAJOR
        block_core_range = ttnn.CoreRange((0, 0), (6, 3))  # 7 rows, 4 columns for COL_MAJOR
        true_core_range = ttnn.CoreRange((0, 0), (6, 0))  # 7 rows, 1 column for COL_MAJOR

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({block_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({true_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_height_bcast_with_block_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 4 * 32)  # height broadcast [1, 7, 1, 128]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 32 * 2, 32)  # [128, 32]
        true_shard_shape = (32, 32)  # [32, 32]
        block_core_range = ttnn.CoreRange((0, 0), (3, 6))  # 4 rows, 7 columns
        true_core_range = ttnn.CoreRange((0, 0), (3, 6))  # 4 rows, 7 columns
    else:
        shard_shape = (32, 2 * 32 * 2)  # [32, 128] for COL_MAJOR
        true_shard_shape = (32, 32)  # [32, 32] for COL_MAJOR
        block_core_range = ttnn.CoreRange((0, 0), (6, 3))  # 7 rows, 4 columns
        true_core_range = ttnn.CoreRange((0, 0), (6, 3))  # 7 rows, 4 columns

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({block_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({true_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_scalar_bcast_with_height_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 1)  # scalar broadcast [1, 7, 1, 1]
    false_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 32 * 2, 4 * 32)  # [128, 128]
        true_shard_shape = (1 * 32, 32)  # [32, 32] for scalar
    else:
        shard_shape = (4 * 32, 2 * 32 * 2)  # [128, 128] for COL_MAJOR
        true_shard_shape = (32, 1 * 32)  # [32, 32] for COL_MAJOR

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_scalar_bcast_with_width_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]
    true_shape = (1, 1, 1, 1)  # scalar broadcast [1, 1, 1, 1]
    false_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]
    output_shape = (2, 1, 2 * 32, 7 * 32)  # [2, 1, 64, 224]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 1 * 2 * 32, 32)  # [128, 32]
        true_shard_shape = (1 * 32, 32)  # [32, 32] for scalar
    else:
        shard_shape = (32, 2 * 1 * 2 * 32)  # [32, 128] for COL_MAJOR
        true_shard_shape = (32, 1 * 32)  # [32, 32] for COL_MAJOR

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=1),  # 1 core: (0,0) to (0,0)
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_scalar_bcast_with_block_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 1)  # scalar broadcast [1, 7, 1, 1]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 32 * 2, 32)  # [128, 32]
        true_shard_shape = (32, 32)  # [32, 32] for scalar
        block_core_range = ttnn.CoreRange((0, 0), (3, 6))  # 4 rows, 7 columns
        true_core_range = ttnn.CoreRange((0, 0), (0, 6))  # 1 row, 7 columns
    else:
        shard_shape = (32, 2 * 32 * 2)  # [32, 128] for COL_MAJOR
        true_shard_shape = (32, 32)  # [32, 32] for COL_MAJOR
        block_core_range = ttnn.CoreRange((0, 0), (6, 3))  # 7 rows, 4 columns for COL_MAJOR
        true_core_range = ttnn.CoreRange((0, 0), (6, 0))  # 7 rows, 1 column for COL_MAJOR

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({block_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({true_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_width_bcast_with_height_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]
    true_shape = (5, 7, 2 * 32, 1)  # width broadcast [5, 7, 64, 1]
    false_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]
    output_shape = (5, 7, 2 * 32, 4 * 32)  # [5, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (11 * 32, 4 * 32)  # [352, 128] - uneven height sharding
    true_shard_shape = (11 * 32, 32)  # [352, 32] - uneven height sharding

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),  # 7 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),  # 7 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_width_bcast_with_width_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]
    true_shape = (1, 1, 2 * 32, 1)  # width broadcast [1, 1, 64, 1]
    false_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]
    output_shape = (1, 2, 2 * 32, 40 * 32)  # [1, 2, 64, 1280]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (32 * 2 * 2, 11 * 32)  # [128, 352] - uneven width sharding
    true_shard_shape = (32 * 2 * 1, 32)  # [64, 32]

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),  # 4 cores
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),  # 1 core
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_width_bcast_with_block_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 3 * 32)  # [2, 7, 64, 96]
    true_shape = (1, 7, 32 * 2, 1)  # width broadcast [1, 7, 64, 1]
    false_shape = (2, 7, 32 * 2, 3 * 32)  # [2, 7, 64, 96]
    output_shape = (2, 7, 32 * 2, 3 * 32)  # [2, 7, 64, 96]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (3 * 32 * 2, 2 * 32)  # [192, 64] - uneven block sharding
    true_shard_shape = (32 * 2, 32)  # [64, 32]

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 4))}),  # 2 rows x 5 cols = 10 cores
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),  # 7 cores
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_height_bcast_with_height_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 4 * 32)  # height broadcast [1, 7, 1, 128]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (3 * 32 * 2, 4 * 32)  # [192, 128] - uneven height sharding
    true_shard_shape = (1 * 32, 4 * 32)  # [32, 128] - uneven height sharding

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),  # 5 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),  # 7 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_height_bcast_with_width_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    # Height broadcast: true broadcasts along height dimension
    predicate_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]
    true_shape = (1, 1, 1, 7 * 32)  # height broadcast [1, 1, 1, 224]
    false_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]
    output_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    # Uneven sharding: 224 total width, shard width = 64
    # 224 / 64 = 3.5 (uneven division)
    shard_shape = (2 * 1 * 64, 64)  # [128, 64] - uneven width sharding
    true_shard_shape = (1 * 32, 64)  # [32, 64]

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),  # 4 cores
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),  # 4 cores
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_height_bcast_with_block_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)

    predicate_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]
    true_shape = (1, 7, 1, 5 * 32)  # height broadcast [1, 7, 1, 160]
    false_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]
    output_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (3 * 32 * 2, 2 * 32)  # [192, 64]
    true_shard_shape = (32 * 2, 2 * 32)  # [64, 64]

    block_core_range = ttnn.CoreRange((0, 0), (2, 4))  # 3 rows x 5 cols = 15 cores

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({block_core_range}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    # Use same core grid for broadcast tensor (ternary kernel limitation for height broadcast)
    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({block_core_range}),  # Same core range as main tensor
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_scalar_bcast_with_height_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (1, 7, 1, 1)  # scalar broadcast [1, 7, 1, 1]
    false_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 2 * 32, 4 * 32)  # [2, 7, 64, 128]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (3 * 32 * 2, 4 * 32)  # [192, 128] - uneven height sharding
    true_shard_shape = (2 * 32, 32)  # [64, 32]

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),  # 5 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),  # 4 cores
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, height_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_scalar_bcast_with_width_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]
    true_shape = (1, 1, 1, 1)  # scalar broadcast [1, 1, 1, 1]
    false_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]
    output_shape = (2, 1, 64, 7 * 32)  # [2, 1, 64, 224]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (2 * 1 * 64, 2 * 32)  # [128, 64] - uneven width sharding
    true_shard_shape = (1 * 32, 32)  # [32, 32]

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),  # 4 cores
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),  # 1 core
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, width_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, width_sharded_mem_config)

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
def test_where_ttt_scalar_bcast_with_block_sharding_uneven(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]
    true_shape = (1, 7, 1, 1)  # scalar broadcast [1, 7, 1, 1]
    false_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]
    output_shape = (2, 7, 32 * 2, 5 * 32)  # [2, 7, 64, 160]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    shard_shape = (3 * 32 * 2, 2 * 32)  # [192, 64] - uneven block sharding
    true_shard_shape = (32, 32)  # [32, 32]

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 4))}),  # 15 cores
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),  # 7 cores
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, block_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, block_sharded_mem_config)

    if out_sharded:
        out_mem_config = block_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_where_ttt_sharded_shardspec_mixed_buffer_type(dtype_pt, dtype_tt, device):
    torch.manual_seed(0)
    dram_grid_size = device.dram_grid_size()
    input_shape = (1, 1, dram_grid_size.x * dram_grid_size.y * 32, 32)

    predicate_pt = torch.randint(0, 2, input_shape, dtype=torch.bfloat16)
    true_pt = torch.rand(input_shape, dtype=torch.bfloat16)
    false_pt = torch.rand(input_shape, dtype=torch.bfloat16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 3))})
    N, C, H, W = input_shape
    n_cores = 12
    import math

    # L1 sharded config for predicate
    shard_spec = ttnn.ShardSpec(
        shard_grid, [math.ceil((N * C * H) / n_cores / 32) * 32, W], ttnn.ShardOrientation.ROW_MAJOR
    )
    predicate_config = ttnn.MemoryConfig(ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    # DRAM sharded config for true tensor
    from tt_py_test_utils_common.utility_functions import divup

    dram_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
        ),
        [
            divup(N * C * H, (dram_grid_size.x * dram_grid_size.y)),
            W,
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    true_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec)

    # False tensor uses DRAM interleaved
    false_config = ttnn.DRAM_MEMORY_CONFIG

    predicate_tt = ttnn.from_torch(
        predicate_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=predicate_config,
    )
    true_tt = ttnn.from_torch(
        true_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=true_config,
    )
    false_tt = ttnn.from_torch(
        false_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=false_config,
    )

    out_pt = torch.where(predicate_pt.bool(), true_pt, false_pt)
    out_tt = ttnn.where(predicate_tt, true_tt, false_tt)
    assert torch_equal_nan(ttnn.to_torch(out_tt), out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
@pytest.mark.parametrize(
    "config_permutation",
    [
        "hwb",  # predicate=HEIGHT, true=WIDTH, false=BLOCK
        "bwh",  # predicate=BLOCK, true=WIDTH, false=HEIGHT
        "whb",  # predicate=WIDTH, true=HEIGHT, false=BLOCK
        "bhw",  # predicate=BLOCK, true=HEIGHT, false=WIDTH
        "wbh",  # predicate=WIDTH, true=BLOCK, false=HEIGHT
        "hbw",  # predicate=HEIGHT, true=BLOCK, false=WIDTH
    ],
)
@pytest.mark.parametrize(
    "out_strategy",
    ["dram", "height", "width", "block"],
)
@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded", WHERE_INPUTS_SHARDED)
def test_where_ttt_identical_mixed_strategy(
    device, dtype_pt, dtype_tt, config_permutation, out_strategy, predicate_sharded, true_sharded, false_sharded
):
    torch.manual_seed(0)
    predicate_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    true_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    false_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]
    output_shape = (2, 7, 32 * 2, 4 * 32)  # [2, 7, 64, 128]

    # Create base sharded memory configs with different strategies
    height_sharded_config = ttnn.create_sharded_memory_config(
        shape=(2 * 32 * 2, 4 * 32),  # [128, 128]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    width_sharded_config = ttnn.create_sharded_memory_config(
        shape=(2 * 7 * 32 * 2, 32),  # [896, 32]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    block_sharded_config = ttnn.create_sharded_memory_config(
        shape=(2 * 32 * 2, 32),  # [128, 32]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),  # 4 rows, 7 columns = 28 cores
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    # Map permutation string to strategies: h=HEIGHT, w=WIDTH, b=BLOCK
    strategy_map = {"h": height_sharded_config, "w": width_sharded_config, "b": block_sharded_config}

    predicate_strategy = config_permutation[0]
    true_strategy = config_permutation[1]
    false_strategy = config_permutation[2]

    predicate_sharded_config = strategy_map[predicate_strategy]
    true_sharded_config = strategy_map[true_strategy]
    false_sharded_config = strategy_map[false_strategy]

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    predicate_tensor = ttnn.from_torch(
        torch_predicate,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, predicate_sharded_config)

    true_tensor = ttnn.from_torch(
        torch_true,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_config)

    false_tensor = ttnn.from_torch(
        torch_false,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, false_sharded_config)

    # Select output memory config based on out_strategy
    if out_strategy == "dram":
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG
    elif out_strategy == "height":
        out_mem_config = height_sharded_config
    elif out_strategy == "width":
        out_mem_config = width_sharded_config
    elif out_strategy == "block":
        out_mem_config = block_sharded_config

    torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)
    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape

    # Test without explicit output memory config
    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch_equal_nan(output_tensor, torch_output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_where_ttt_height_bcast_mixed_strategy_mixed_L1(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    predicate_shape = torch.Size([2, 7, 32 * 2, 4 * 32])  # [2, 7, 64, 128]
    true_shape = torch.Size([1, 7, 1, 4 * 32])  # [1, 7, 1, 128] - height broadcast
    false_shape = torch.Size([1, 7, 1, 4 * 32])  # [1, 7, 1, 128] - height broadcast

    predicate_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 4 * 32],  # [128, 128]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 32, 32],  # [224, 32]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    false_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 32, 32],  # [224, 32]
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    import itertools

    input_combinations = itertools.product(
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, predicate_sharded_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, true_sharded_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, false_sharded_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, predicate_sharded_config],
    )

    for pred_config, true_config, false_config, out_config in input_combinations:
        torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
        torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
        torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

        predicate_tensor = ttnn.from_torch(
            torch_predicate,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=pred_config,
        )

        true_tensor = ttnn.from_torch(
            torch_true,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=true_config,
        )

        false_tensor = ttnn.from_torch(
            torch_false,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=false_config,
        )

        torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)
        output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_config)
        output_tensor = ttnn.to_torch(output_tensor)
        assert torch_equal_nan(output_tensor, torch_output_tensor)
        assert output_tensor.shape == predicate_shape

        # Test without explicit output memory config
        torch_output_tensor = torch.where(torch_predicate.bool(), torch_true, torch_false)
        output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor)
        output_tensor = ttnn.to_torch(output_tensor)
        assert torch_equal_nan(output_tensor, torch_output_tensor)
        assert output_tensor.shape == predicate_shape


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_ternary_sharded_bcast_identical_sdxl(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([1, 1, 4096, 640])
    b_shape = torch.Size([1, 1, 4096, 640])
    c_shape = torch.Size([1, 1, 4096, 640])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [512, 128],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 7))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = ((ttnn.L1_MEMORY_CONFIG, a_sharded_config, a_sharded_config),)

    for a_config, b_config, c_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)
        c_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(c_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )
        c_tt = ttnn.from_torch(
            c_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=c_config,
        )

        out_pt = torch.addcmul(a_pt, b_pt, c_pt)
        out_tt_sharded = ttnn.addcmul(a_tt, b_tt, c_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


def test_ternary_reshard(device):
    torch.manual_seed(0)
    # Create input tensors (32x8192 = 1x256 tiles)
    torch_a = torch.randn(32, 8192, dtype=torch.bfloat16)
    torch_b = torch.randn(32, 8192, dtype=torch.bfloat16)
    torch_c = torch.randn(32, 8192, dtype=torch.bfloat16)

    # Convert to TTNN tensors on device (DRAM interleaved)
    a = ttnn.from_torch(torch_a, device=device, layout=ttnn.TILE_LAYOUT)
    b = ttnn.from_torch(torch_b, device=device, layout=ttnn.TILE_LAYOUT)
    c = ttnn.from_torch(torch_c, device=device, layout=ttnn.TILE_LAYOUT)

    # Shard both inputs to 64 cores (8x8 grid)
    shard_spec_64 = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
        (32, 128),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config_64 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec_64)

    # Output shard spec: 32 cores (first 4 columns of 8x8 grid)
    shard_spec_32 = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
        (32, 256),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config_32 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec_32)

    expected = torch.addcmul(torch_a, torch_b, torch_c)
    a_sharded = ttnn.to_memory_config(a, mem_config_64)
    b_sharded = ttnn.to_memory_config(b, mem_config_64)
    c_sharded = ttnn.to_memory_config(c, mem_config_64)
    result = ttnn.addcmul(a_sharded, b_sharded, c_sharded, memory_config=mem_config_32)
    result = ttnn.to_torch(result)
    assert_with_pcc(expected, result)

    a_sharded = ttnn.to_memory_config(a, mem_config_32)
    b_sharded = ttnn.to_memory_config(b, mem_config_32)
    c_sharded = ttnn.to_memory_config(c, mem_config_32)
    result = ttnn.addcmul(a_sharded, b_sharded, c_sharded, memory_config=mem_config_64)
    result = ttnn.to_torch(result)
    assert_with_pcc(expected, result)


@pytest.mark.parametrize(
    "output_memory_config",
    [
        ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG,
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_ternary_sharded_half_mem_config(device, input_shard_orientation, output_memory_config):
    """Test ternary addcmul with generic sharded memory configs that inherit shard spec from inputs"""
    torch.manual_seed(0)
    torch_input_a = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_input_b = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_input_c = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_output = torch.addcmul(torch_input_a, torch_input_b, torch_input_c)

    # Create sharded input configuration
    if output_memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard_config = ttnn.create_sharded_memory_config(
            shape=(32, 64),
            core_grid=ttnn.CoreGrid(y=4, x=8),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=input_shard_orientation,
            use_height_and_width_as_shard_shape=True,
        )
    else:  # WIDTH_SHARDED or BLOCK_SHARDED
        shard_config = ttnn.create_sharded_memory_config(
            shape=(1024, 64),
            core_grid=ttnn.CoreGrid(y=1, x=1),
            strategy=ttnn.ShardStrategy.WIDTH
            if output_memory_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
            else ttnn.ShardStrategy.BLOCK,
            orientation=input_shard_orientation,
            use_height_and_width_as_shard_shape=True,
        )

    input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)
    input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)
    input_c = ttnn.from_torch(torch_input_c, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)

    output = ttnn.addcmul(input_a, input_b, input_c, memory_config=output_memory_config)
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output)


def test_ternary_bcast_sharded_output_half_mem_config(device):
    """Test ternary addcmul broadcast with generic sharded memory config inheriting from sharded input"""
    torch.manual_seed(0)
    # Use same rank (4) for b/c as output so adjust_to_shape gets correct "height" volume when inheriting shard spec.
    # a (2,7,64,128) + b,c (1,1,64,128) -> output (2,7,64,128)
    torch_input_a = torch.rand((2, 7, 64, 128), dtype=torch.bfloat16)
    torch_input_b = torch.rand((1, 1, 64, 128), dtype=torch.bfloat16)
    torch_input_c = torch.rand((1, 1, 64, 128), dtype=torch.bfloat16)
    torch_output = torch.addcmul(torch_input_a, torch_input_b, torch_input_c)

    # Create height sharded config for inputs B and C (2 rows x 1 col grid); shard shape (32, 128) for height 64
    b_shard_config = ttnn.create_sharded_memory_config(
        shape=(32, 128),
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=b_shard_config, device=device)
    input_c = ttnn.from_torch(torch_input_c, layout=ttnn.TILE_LAYOUT, memory_config=b_shard_config, device=device)

    output = ttnn.addcmul(input_a, input_b, input_c, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output)

    # swap a with b (a now sharded, b unsharded); need a shard config that fits a's shape (2,7,64,128) -> height 896
    a_shard_config = ttnn.create_sharded_memory_config(
        shape=(448, 128),  # 896/2 cores
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_a_sharded = ttnn.from_torch(
        torch_input_a, layout=ttnn.TILE_LAYOUT, memory_config=a_shard_config, device=device
    )
    input_b_dram = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.addcmul(input_a_sharded, input_b_dram, input_c, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output)


def test_ternary_resolve_mem_config_from_largest_shard_grid(device):
    """Test that when memory_config is not passed, output config is resolved from the input with most cores.
    Exercises resolve_mem_config_actual(): pick A/B/C with largest num_cores() (not grid.size())."""
    torch.manual_seed(0)
    # Same shape for addcmul; tensor (32, 32, 64) -> 1024 rows, 64 cols for HEIGHT sharding
    shape = (32, 32, 64)
    torch_input_a = torch.rand(shape, dtype=torch.bfloat16)
    torch_input_b = torch.rand(shape, dtype=torch.bfloat16)
    torch_input_c = torch.rand(shape, dtype=torch.bfloat16)
    torch_output = torch.addcmul(torch_input_a, torch_input_b, torch_input_c)

    # The input with most cores (input_b with 8 cores) for output config.
    shard_config_2_cores = ttnn.create_sharded_memory_config(
        shape=(512, 64),
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    shard_config_4_cores = ttnn.create_sharded_memory_config(
        shape=(256, 64),
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    shard_config_8_cores = ttnn.create_sharded_memory_config(
        shape=(128, 64),
        core_grid=ttnn.CoreGrid(y=8, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_2_cores, device=device)
    input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_8_cores, device=device)
    input_c = ttnn.from_torch(torch_input_c, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_4_cores, device=device)

    # Do not pass memory_config: forces resolution from inputs (largest num_cores = input_b, 8 cores)
    output_tt = ttnn.addcmul(input_a, input_b, input_c)

    # Verify that the correct input was chosen: output should inherit from input_b (8 cores) -> shard shape (128, 64)
    out_mem = ttnn.get_memory_config(output_tt)
    assert out_mem.shard_spec is not None, "Output should be sharded when resolving from inputs"
    assert (
        out_mem.shard_spec.shape[0] == 128 and out_mem.shard_spec.shape[1] == 64
    ), "Output should use 8-core config from input_b (shard shape (128, 64)), not 2 or 4 cores"
    if hasattr(out_mem.shard_spec.grid, "num_cores"):
        assert out_mem.shard_spec.grid.num_cores() == 8, "Output grid should have 8 cores (from input_b)"

    output = ttnn.to_torch(output_tt)
    assert_with_pcc(torch_output, output)


def test_ternary_resolve_mem_config_with_grid_size_two(device):
    """One input uses a CoreRangeSet with 2 ranges (grid.size() == 2) and most cores; others use 1 range.
    Resolution is by num_cores(), so output comes from B (12 cores, grid.size() == 2)."""
    torch.manual_seed(0)
    shape = (1, 24, 32, 64)  # 768 rows, divisible by 4, 8, 12
    torch_input_a = torch.rand(shape, dtype=torch.bfloat16)
    torch_input_b = torch.rand(shape, dtype=torch.bfloat16)
    torch_input_c = torch.rand(shape, dtype=torch.bfloat16)
    torch_output = torch.addcmul(torch_input_a, torch_input_b, torch_input_c)

    # A: 4 cores, 1 range (2x2) -> grid.size() == 1
    shard_config_4_1_range = ttnn.create_sharded_memory_config(
        shape=(192, 64),  # 768/4
        core_grid=ttnn.CoreGrid(y=2, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    # B: 12 cores, 2 ranges (row 0: 6 cores, row 1: 6 cores) -> grid.size() == 2, most cores
    grid_2_ranges = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange((0, 0), (0, 5)),  # 6 cores
            ttnn.CoreRange((1, 0), (1, 5)),  # 6 cores
        }
    )
    shard_config_12_2_ranges = ttnn.create_sharded_memory_config(
        shape=(64, 64),  # 768/12
        core_grid=grid_2_ranges,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    # C: 8 cores, 1 range (2x4) -> grid.size() == 1
    shard_config_8_1_range = ttnn.create_sharded_memory_config(
        shape=(96, 64),  # 768/8
        core_grid=ttnn.CoreGrid(y=2, x=4),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_a = ttnn.from_torch(
        torch_input_a, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_4_1_range, device=device
    )
    input_b = ttnn.from_torch(
        torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_12_2_ranges, device=device
    )
    input_c = ttnn.from_torch(
        torch_input_c, layout=ttnn.TILE_LAYOUT, memory_config=shard_config_8_1_range, device=device
    )

    # B has grid.size() == 2 and 12 cores (most). Resolution by num_cores picks B -> output grid.size() == 2.
    output_tt = ttnn.addcmul(input_a, input_b, input_c)

    out_mem = ttnn.get_memory_config(output_tt)
    assert out_mem.shard_spec is not None
    assert out_mem.shard_spec.shape[0] == 64 and out_mem.shard_spec.shape[1] == 64
    if hasattr(out_mem.shard_spec.grid, "num_cores"):
        assert out_mem.shard_spec.grid.num_cores() == 12
    if hasattr(out_mem.shard_spec.grid, "size"):
        assert out_mem.shard_spec.grid.size() == 2, "Output came from B (2 ranges, 12 cores)"

    output = ttnn.to_torch(output_tt)
    assert_with_pcc(torch_output, output)


@pytest.mark.parametrize("predicate_sharded, true_sharded, false_sharded, out_sharded", WHERE_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_where_ttt_outer_bcast_with_height_sharding(
    device, predicate_sharded, true_sharded, false_sharded, out_sharded, shard_orientation
):
    # NOTE: Native L1 sharding is enabled only when all tensor inputs have identical shapes
    # and identical memory configs (see is_native_L1_sharding in ternary_op_utils.cpp).
    # When enabled, the whole shard is pre-populated into the CB (bulk reserve/push).
    # Otherwise, per-tile NOC reads are performed via TensorAccessor (interleaved fallback).
    predicate_shape = (2, 7, 2 * 32, 4 * 32)
    true_shape = (1, 7, 2 * 32, 4 * 32)  # outer broadcast on N (2 -> 1); H/W identical
    false_shape = (2, 7, 2 * 32, 4 * 32)
    output_shape = (2, 7, 2 * 32, 4 * 32)

    torch_predicate = torch.randint(0, 2, predicate_shape, dtype=torch.bfloat16)
    torch_true = torch.rand(true_shape, dtype=torch.bfloat16)
    torch_false = torch.rand(false_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        pred_shard_shape = (2 * 32 * 2, 4 * 32)  # [128, 128]
        true_shard_shape = (1 * 32 * 2, 4 * 32)  # [64, 128]
    else:
        pred_shard_shape = (4 * 32, 2 * 32 * 2)  # [128, 128] for COL_MAJOR
        true_shard_shape = (4 * 32, 1 * 32 * 2)  # [128, 64] for COL_MAJOR

    pred_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=pred_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    true_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=true_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),  # 7 cores: (0,0) to (0,6)
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.where(torch_predicate.bool(), torch_true, torch_false)

    predicate_tensor = ttnn.from_torch(
        torch_predicate, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if predicate_sharded:
        predicate_tensor = ttnn.to_memory_config(predicate_tensor, pred_sharded_mem_config)

    true_tensor = ttnn.from_torch(
        torch_true, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if true_sharded:
        true_tensor = ttnn.to_memory_config(true_tensor, true_sharded_mem_config)

    false_tensor = ttnn.from_torch(
        torch_false, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if false_sharded:
        false_tensor = ttnn.to_memory_config(false_tensor, pred_sharded_mem_config)

    if out_sharded:
        out_mem_config = pred_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.where(predicate_tensor, true_tensor, false_tensor, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch_equal_nan(output_tensor, torch_output)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize(
    "shape, shard_strategy, shard_shape_row_major, shard_shape_col_major, core_grid",
    [
        # BLOCK sharding
        (
            (1, 1, 1024, 1024),
            ttnn.ShardStrategy.BLOCK,
            (1024 // 2, 1024 // 4),
            (1024 // 2, 1024 // 4),
            ttnn.CoreGrid(y=2, x=4),
        ),
        # HEIGHT sharding
        (
            (1, 1, 256, 256),
            ttnn.ShardStrategy.HEIGHT,
            (256 // 4, 256),
            (256, 256 // 4),
            ttnn.CoreGrid(y=4, x=1),
        ),
        # WIDTH sharding
        (
            (1, 1, 256, 256),
            ttnn.ShardStrategy.WIDTH,
            (256, 256 // 4),
            (256 // 4, 256),
            ttnn.CoreGrid(y=1, x=4),
        ),
    ],
)
@pytest.mark.parametrize("input_sharded, end_sharded, out_sharded", LERP_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_no_bcast_with_sharding(
    device,
    shape,
    shard_strategy,
    shard_shape_row_major,
    shard_shape_col_major,
    core_grid,
    input_sharded,
    end_sharded,
    out_sharded,
    shard_orientation,
):
    torch.manual_seed(0)
    weight = 0.5
    torch_input = torch.rand(shape, dtype=torch.bfloat16)
    torch_end = torch.rand(shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = shard_shape_row_major
    else:
        shard_shape = shard_shape_col_major

    sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=core_grid,
        strategy=shard_strategy,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, sharded_mem_config)

    if out_sharded:
        out_mem_config = sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == shape


@pytest.mark.parametrize("input_sharded", [True, False])
@pytest.mark.parametrize("out_sharded", [True, False])
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_scalar_bcast_with_height_sharding(device, input_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (2, 7, 2 * 32, 4 * 32)
    end_shape = (1, 7, 1, 1)
    output_shape = (2, 7, 2 * 32, 4 * 32)
    weight = 0.3

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 32 * 2, 4 * 32)
    else:
        shard_shape = (4 * 32, 2 * 32 * 2)

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, height_sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("input_sharded, end_sharded, out_sharded", LERP_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_outer_bcast_with_height_sharding(device, input_sharded, end_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (2, 7, 2 * 32, 4 * 32)
    end_shape = (1, 7, 2 * 32, 4 * 32)
    output_shape = (2, 7, 2 * 32, 4 * 32)
    weight = 0.4

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        input_shard_shape = (2 * 32 * 2, 4 * 32)
        end_shard_shape = (1 * 32 * 2, 4 * 32)
    else:
        input_shard_shape = (4 * 32, 2 * 32 * 2)
        end_shard_shape = (4 * 32, 1 * 32 * 2)

    input_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=input_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    end_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=end_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, input_sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, end_sharded_mem_config)

    if out_sharded:
        out_mem_config = input_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("input_sharded, end_sharded, out_sharded", LERP_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_outer_bcast_with_width_sharding(device, input_sharded, end_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (1, 2, 2 * 32, 7 * 32)
    end_shape = (1, 1, 2 * 32, 7 * 32)
    output_shape = (1, 2, 2 * 32, 7 * 32)
    weight = 0.6

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        input_shard_shape = (2 * 1 * 2 * 32, 32)
        end_shard_shape = (1 * 1 * 2 * 32, 32)
    else:
        input_shard_shape = (32, 2 * 1 * 2 * 32)
        end_shard_shape = (32, 1 * 1 * 2 * 32)

    input_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=input_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    end_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=end_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, input_sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, end_sharded_mem_config)

    if out_sharded:
        out_mem_config = input_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("end_sharded", [True, False])
@pytest.mark.parametrize("out_sharded", [True, False])
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_row_col_bcast_with_height_sharding(device, end_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (1, 1, 1, 4 * 32)
    end_shape = (1, 1, 4 * 32, 1)
    output_shape = (1, 1, 4 * 32, 4 * 32)
    weight = 0.5

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        out_shard_shape = (1 * 32, 4 * 32)
        end_shard_shape = (1 * 32, 1 * 32)
    else:
        out_shard_shape = (4 * 32, 1 * 32)
        end_shard_shape = (1 * 32, 1 * 32)

    out_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=out_shard_shape,
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    end_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=end_shard_shape,
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, end_sharded_mem_config)

    if out_sharded:
        out_mem_config = out_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("end_sharded", [True, False])
@pytest.mark.parametrize("out_sharded", [True, False])
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_row_bcast_with_height_sharding(device, end_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (1, 1, 1, 4 * 32)
    end_shape = (1, 1, 4 * 32, 4 * 32)
    output_shape = (1, 1, 4 * 32, 4 * 32)
    weight = 0.5

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (1 * 32, 4 * 32)
    else:
        shard_shape = (4 * 32, 1 * 32)

    height_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, height_sharded_mem_config)

    if out_sharded:
        out_mem_config = height_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("row_is_input", [False, True])
def test_lerp_tts_row_bcast_width_sharded_output_with_padded_operand(device, row_is_input):
    full = torch.tensor([[2, 4], [6, 8]], dtype=torch.bfloat16)
    full = full.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    row = torch.tensor([[10, 12]], dtype=torch.bfloat16).repeat_interleave(32, dim=1)

    dram = ttnn.DRAM_MEMORY_CONFIG
    tt_full = ttnn.from_torch(full, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
    tt_full = ttnn.tilize_with_val_padding(tt_full, [64, 128], 0.0, memory_config=dram)
    tt_row = ttnn.from_torch(row, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    shard = ttnn.ShardSpec(grid, [64, 32], ttnn.ShardOrientation.ROW_MAJOR)
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard)

    start, end = (tt_row, tt_full) if row_is_input else (tt_full, tt_row)
    torch_start, torch_end = (row, full) if row_is_input else (full, row)
    result = ttnn.lerp(start, end, 0.5, memory_config=memory_config)
    torch.testing.assert_close(ttnn.to_torch(result), torch.lerp(torch_start, torch_end, 0.5), atol=0, rtol=0)


@pytest.mark.parametrize("op", ["lerp", "mac"])
@pytest.mark.parametrize("row_is_input", [False, True])
def test_ternary_row_bcast_with_height_and_width_padding(device, op, row_is_input):
    grid = device.compute_with_storage_grid_size()
    # More channels than cores forces at least one core to read across a channel boundary.
    channels = grid.x * grid.y + 1
    full = (torch.arange(channels * 4).reshape(channels, 2, 2) % 31 + 1).to(torch.bfloat16)
    full = full.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)
    row = torch.tensor([[10, 12]], dtype=torch.bfloat16).repeat_interleave(32, dim=1)

    dram = ttnn.DRAM_MEMORY_CONFIG
    tt_full = ttnn.from_torch(full, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
    tt_full = ttnn.tilize_with_val_padding(tt_full, [channels, 96, 128], 0.0, memory_config=dram)
    tt_row = ttnn.from_torch(row, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

    tt_a, tt_b = (tt_row, tt_full) if row_is_input else (tt_full, tt_row)
    a, b = (row, full) if row_is_input else (full, row)
    if op == "lerp":
        result = ttnn.lerp(tt_a, tt_b, 0.5, memory_config=dram)
        expected = torch.lerp(a, b, 0.5)
    else:
        result = ttnn.mac(tt_a, 2.0, tt_b, memory_config=dram)
        expected = a * 2.0 + b
    torch.testing.assert_close(ttnn.to_torch(result), expected, atol=0, rtol=0)


@pytest.mark.parametrize("input_sharded, end_sharded, out_sharded", LERP_SHARDED)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_col_bcast_with_height_sharding(device, input_sharded, end_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (1, 1, 4 * 32, 4 * 32)
    end_shape = (1, 1, 4 * 32, 1)
    output_shape = (1, 1, 4 * 32, 4 * 32)
    weight = 0.5

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        input_shard_shape = (1 * 32, 4 * 32)
        end_shard_shape = (1 * 32, 1 * 32)
    else:
        input_shard_shape = (4 * 32, 1 * 32)
        end_shard_shape = (1 * 32, 1 * 32)

    input_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=input_shard_shape,
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    end_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=end_shard_shape,
        core_grid=ttnn.CoreGrid(y=4, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, input_sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if end_sharded:
        end_tensor = ttnn.to_memory_config(end_tensor, end_sharded_mem_config)

    if out_sharded:
        out_mem_config = input_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("input_sharded", [True, False])
@pytest.mark.parametrize("out_sharded", [True, False])
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_lerp_tts_scalar_bcast_with_width_sharding(device, input_sharded, out_sharded, shard_orientation):
    torch.manual_seed(0)
    input_shape = (1, 2, 2 * 32, 7 * 32)
    end_shape = (1, 1, 1, 1)
    output_shape = (1, 2, 2 * 32, 7 * 32)
    weight = 0.7

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_end = torch.rand(end_shape, dtype=torch.bfloat16)

    if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = (2 * 1 * 2 * 32, 32)
    else:
        shard_shape = (32, 2 * 1 * 2 * 32)

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=7),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=shard_orientation,
        use_height_and_width_as_shard_shape=True,
    )

    torch_output = torch.lerp(torch_input, torch_end, weight)

    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if input_sharded:
        input_tensor = ttnn.to_memory_config(input_tensor, width_sharded_mem_config)

    end_tensor = ttnn.from_torch(
        torch_end, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if out_sharded:
        out_mem_config = width_sharded_mem_config
    else:
        out_mem_config = ttnn.DRAM_MEMORY_CONFIG

    output_tensor = ttnn.lerp(input_tensor, end_tensor, weight, memory_config=out_mem_config)
    if out_sharded:
        assert output_tensor.memory_config().is_sharded()
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output, output_tensor)
    assert output_tensor.shape == output_shape


@pytest.mark.parametrize("nd_sharded_inputs", [False, True], ids=["interleaved_inputs", "nd_sharded_inputs"])
def test_where_nd_sharded_preallocated_output(device, nd_sharded_inputs):
    """A preallocated ND-sharded output has no 2D shard spec for the worker grid or shape check to read."""
    torch.manual_seed(0)
    shape = torch.Size([1, 1, 128, 32])
    nd_shard_config = ttnn.MemoryConfig(
        ttnn.BufferType.DRAM,
        ttnn.NdShardSpec(
            shard_shape=ttnn.Shape([1, 1, 64, 64]),
            grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 0))}),
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    torch_cond = torch.randint(0, 2, shape).bfloat16()
    torch_true = torch.randn(shape).bfloat16()
    torch_false = torch.randn(shape).bfloat16()

    def to_device(t, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )

    out = to_device(torch.zeros(shape).bfloat16(), nd_shard_config)
    assert out.memory_config().shard_spec is None

    input_config = nd_shard_config if nd_sharded_inputs else ttnn.DRAM_MEMORY_CONFIG
    ttnn.where(
        to_device(torch_cond, input_config),
        to_device(torch_true, input_config),
        to_device(torch_false, input_config),
        output_tensor=out,
    )
    assert torch.equal(ttnn.to_torch(out), torch.where(torch_cond.bool(), torch_true, torch_false))


@pytest.mark.parametrize("op", ["lerp", "addcmul", "mac", "where"])
@pytest.mark.parametrize("nd_operand", ["a", "b", "c"])
@pytest.mark.parametrize("explicit_out", [False, True], ids=["inherited_out", "explicit_nd_out"])
def test_ternary_nd_sharded_operand(device, op, nd_operand, explicit_out):
    """An ND-sharded operand whose sharding has no 2D equivalent has an empty shard_spec."""
    if op == "lerp" and nd_operand == "c":
        pytest.skip("lerp takes a scalar weight here")
    torch.manual_seed(0)
    shape = (1, 1, 224, 224)
    nd_config = ttnn.MemoryConfig(
        ttnn.BufferType.L1,
        ttnn.NdShardSpec(
            shard_shape=ttnn.Shape([1, 1, 32, 32]),
            grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 1))}),
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    a, b, c = (torch.randint(-16, 17, shape).bfloat16() / 8 for _ in range(3))

    def to_device(t, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )

    tt_a, tt_b, tt_c = (
        to_device(t, nd_config if name == nd_operand else ttnn.DRAM_MEMORY_CONFIG) for name, t in zip("abc", (a, b, c))
    )
    assert {"a": tt_a, "b": tt_b, "c": tt_c}[nd_operand].memory_config().shard_spec is None
    kwargs = {"memory_config": nd_config} if explicit_out else {}
    af, bf, cf = a.float(), b.float(), c.float()
    if op == "lerp":
        out, expected = ttnn.lerp(tt_a, tt_b, 0.5, **kwargs), af + 0.5 * (bf - af)
    elif op == "addcmul":
        out, expected = ttnn.addcmul(tt_a, tt_b, tt_c, value=0.5, **kwargs), af + 0.5 * bf * cf
    elif op == "mac":
        out, expected = ttnn.mac(tt_a, tt_b, tt_c, **kwargs), af * bf + cf
    else:
        out, expected = ttnn.where(tt_a, tt_b, tt_c, **kwargs), torch.where(af != 0, bf, cf)

    # lerp and mac default the output to the first operand's memory config.
    if explicit_out or nd_operand == "a" or op in ("addcmul", "where"):
        assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    else:
        assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    torch.testing.assert_close(ttnn.to_torch(out).float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("explicit_out", [False, True], ids=["inherited_out", "explicit_nd_out"])
def test_where_nd_sharded_output_l1_interleaved_inputs(device, explicit_out):
    """An ND L1 output config must not select the native 2D-sharded path."""
    torch.manual_seed(0)
    shape = (1, 1, 224, 224)
    nd_config = ttnn.MemoryConfig(
        ttnn.BufferType.L1,
        ttnn.NdShardSpec(
            shard_shape=ttnn.Shape([1, 1, 32, 32]),
            grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 1))}),
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    cond = torch.randint(0, 2, shape).bfloat16()
    t, f = torch.randn(shape).bfloat16(), torch.randn(shape).bfloat16()
    tt = [
        ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        for x in (cond, t, f)
    ]
    if explicit_out:
        out = ttnn.where(*tt, memory_config=nd_config)
    else:
        out = ttnn.from_torch(
            torch.zeros(shape).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=nd_config,
        )
        ttnn.where(*tt, output_tensor=out)
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert torch.equal(ttnn.to_torch(out), torch.where(cond.bool(), t, f))


@pytest.mark.skipif(is_slow_dispatch(), reason="sub-device managers are unsupported with slow dispatch")
@pytest.mark.parametrize(
    "inputs_nd_sharded, explicit_out",
    [(True, False), (True, True), (False, True)],
    ids=["nd_inputs-inherited_out", "nd_inputs-explicit_nd_out", "interleaved_inputs-explicit_nd_out"],
)
def test_where_nd_sharded_on_second_sub_device(device, inputs_nd_sharded, explicit_out):
    """An ND-sharded output on the second sub-device runs on that sub-device's workers."""
    sub_device_0 = ttnn.SubDevice([ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 3))})])
    sub_device_1 = ttnn.SubDevice([ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (5, 1))})])
    manager = device.create_sub_device_manager([sub_device_0, sub_device_1], 3200)
    device.load_sub_device_manager(manager)
    try:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (5, 1))})
        nd_config = ttnn.MemoryConfig(
            ttnn.BufferType.L1,
            ttnn.NdShardSpec(
                shard_shape=ttnn.Shape([1, 1, 64, 64]),
                grid=grid,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
            ),
        )
        torch.manual_seed(0)
        shape = (1, 1, 128, 192)
        cond = torch.randint(0, 2, shape).bfloat16()
        t, f = torch.randn(shape).bfloat16(), torch.randn(shape).bfloat16()
        input_config = nd_config if inputs_nd_sharded else ttnn.L1_MEMORY_CONFIG
        tt = [
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=input_config)
            for x in (cond, t, f)
        ]
        out = ttnn.where(*tt, memory_config=nd_config) if explicit_out else ttnn.where(*tt)
        ttnn.synchronize_device(device, sub_device_ids=[ttnn.SubDeviceId(1)])
        assert out.memory_config().shard_spec is None
        assert out.memory_config().nd_shard_spec.grid == grid
        assert torch.equal(ttnn.to_torch(out), torch.where(cond.bool(), t, f))
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def _sub_device_delay_program(cores, iterations):
    runtime_args = ttnn.RuntimeArgs()
    for core_range in cores.ranges():
        for x in range(core_range.start.x, core_range.end.x + 1):
            for y in range(core_range.start.y, core_range.end.y + 1):
                runtime_args[x][y] = [iterations]
    kernel = ttnn.KernelDescriptor(
        kernel_source="tests/tt_metal/tt_metal/test_kernels/misc/sub_device/delay.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[],
        runtime_args=runtime_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])


@pytest.mark.skipif(is_slow_dispatch(), reason="sub-device managers are unsupported with slow dispatch")
@pytest.mark.parametrize("a_sharding", ["height", "nd"])
def test_where_inherited_sharded_output_runs_on_its_sub_device(device, a_sharding):
    """With a sharded `a`, DRAM `b`/`c` and no memory_config, the inferred output lives on the second sub-device,
    so `where` must run there: a read that waits only for that sub-device must see its output (#64037)."""
    sd0_cores = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 3))})
    sd1_cores = ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (5, 3))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([sd0_cores]), ttnn.SubDevice([sd1_cores])], 3200)
    device.load_sub_device_manager(manager)
    try:
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (4, 3))})
        if a_sharding == "height":
            a_config = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(shard_grid, [32, 128], ttnn.ShardOrientation.ROW_MAJOR),
            )
        else:
            a_config = ttnn.MemoryConfig(
                ttnn.BufferType.L1,
                ttnn.NdShardSpec(
                    ttnn.Shape([1, 1, 32, 32]),
                    ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (4, 2))}),
                    ttnn.ShardOrientation.ROW_MAJOR,
                    ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
                ),
            )
        shape = (1, 1, 128, 128)
        cond = (torch.arange(128 * 128).reshape(shape) % 2).bfloat16()
        t, f = torch.full(shape, 2.0).bfloat16(), torch.full(shape, 0.5).bfloat16()
        expected = torch.where(cond.bool(), t, f)
        tt_cond = ttnn.from_torch(
            cond, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=a_config
        )
        tt_t, tt_f = (ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for x in (t, f))
        if a_sharding == "nd":
            assert tt_cond.memory_config().shard_spec is None

        # Compile and cache the op first, so the timed call below only dispatches.
        warm = ttnn.where(tt_cond, tt_t, tt_f)
        assert torch.equal(ttnn.to_torch(warm), expected)
        output_config = warm.memory_config()
        ttnn.deallocate(warm)
        # Leave a known value where the output will be allocated, so an unwritten output is detectable.
        placeholder = ttnn.from_torch(
            torch.full(shape, -7.0).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=output_config,
        )
        ttnn.deallocate(placeholder)

        dummy = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        # Compile the delay kernel first, so the calibration below times only its run.
        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, 1))
        ttnn.synchronize_device(device)
        # Calibrate the delay kernel to roughly one second on this device.
        start = time.monotonic()
        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, 5_000_000))
        ttnn.synchronize_device(device)
        iterations = int(5_000_000 / max(time.monotonic() - start, 1e-3))

        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, iterations))
        device.set_sub_device_stall_group([ttnn.SubDeviceId(1)])
        try:
            out = ttnn.where(tt_cond, tt_t, tt_f)
            early = ttnn.to_torch(out)
        finally:
            device.reset_sub_device_stall_group()
            ttnn.synchronize_device(device)
        assert out.memory_config() == output_config
        assert torch.equal(early, expected), f"{int((early == -7).sum())} elements were read before `where` wrote them"
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)
