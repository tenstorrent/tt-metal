# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch


def last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])


# Two ranges, so the work split has to move from one to the other.
def two_separate_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 3, 0), ttnn.CoreCoord(grid.x - 3, grid.y - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
        ]
    )


# Off the cores the refusal tests pass as sub_core_grids and off their shard grid. Loaded as the only sub-device, it
# turns any launch before a refusal into an "in no sub-device" error, which fails the expected match.
def second_column(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, grid.y - 1))])


@contextlib.contextmanager
def only_sub_device(device, cores):
    # With these cores as the only sub-device, Metal refuses any kernel placed off them.
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    try:
        device.load_sub_device_manager(manager)
        yield
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def device_tensor(device, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    return ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


# Each shape has more tiles than two columns hold, so without placement the op spreads past them.
# 63 tiles split unevenly; the rank 3 shape goes through the view to 4D.
WH_SHAPES = [[1, 3, 224, 96], [2, 1, 256, 512], [3, 320, 192]]


@pytest.mark.parametrize("shape", WH_SHAPES)
@pytest.mark.parametrize("make_cores", [last_two_columns, two_separate_columns], ids=lambda f: f.__name__)
@skip_for_slow_dispatch()
def test_transpose_wh_sub_core_grids(device, shape, make_cores, expect_error):
    torch.manual_seed(0)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    cores = make_cores(device)
    with only_sub_device(device, cores):
        with expect_error(RuntimeError, "in no sub-device"):
            ttnn.transpose(input_tensor, -2, -1)
        output = ttnn.transpose(input_tensor, -2, -1, sub_core_grids=cores)
        assert_equal(torch_input.transpose(-2, -1), ttnn.to_torch(output))


# Both dims are 1 or equal, so transpose only clones into the new memory config. bfloat8_b with equal dims also goes
# through bfloat16 and back.
@pytest.mark.parametrize("dims, dtype", [((0, 1), ttnn.bfloat16), ((1, 1), ttnn.bfloat8_b)])
@skip_for_slow_dispatch()
def test_transpose_no_op_sub_core_grids(device, dims, dtype, expect_error):
    torch.manual_seed(0)
    input_tensor = device_tensor(device, [1, 1, 192, 128], dtype=dtype)
    expected = ttnn.to_torch(input_tensor).transpose(*dims)
    cores = last_two_columns(device)
    with only_sub_device(device, cores):
        with expect_error(RuntimeError, "in no sub-device"):
            ttnn.transpose(input_tensor, *dims, memory_config=ttnn.L1_MEMORY_CONFIG)
        output = ttnn.transpose(input_tensor, *dims, memory_config=ttnn.L1_MEMORY_CONFIG, sub_core_grids=cores)
        assert output.dtype == dtype
        assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("shape", WH_SHAPES)
@skip_for_slow_dispatch()
def test_transpose_wh_without_sub_core_grids(device, shape):
    torch.manual_seed(0)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.transpose(input_tensor, -2, -1)
    assert_equal(torch_input.transpose(-2, -1), ttnn.to_torch(output))


# HC, CN, NH, NW and CW take other factories or permute. bfloat8_b must raise before its bfloat16 typecast runs.
@pytest.mark.parametrize("dims", [(1, 2), (0, 1), (0, 2), (0, 3), (1, 3)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@skip_for_slow_dispatch()
def test_transpose_sub_core_grids_raises_for_other_dims(device, dims, dtype, expect_error):
    input_tensor = device_tensor(device, [2, 3, 64, 96], dtype=dtype)
    with only_sub_device(device, second_column(device)):
        with expect_error(RuntimeError, "sub_core_grids supports only the last two dims"):
            ttnn.transpose(input_tensor, *dims, sub_core_grids=last_two_columns(device))


@skip_for_slow_dispatch()
def test_transpose_sub_core_grids_raises_for_row_major(device, expect_error):
    input_tensor = device_tensor(device, [1, 2, 64, 96], layout=ttnn.ROW_MAJOR_LAYOUT)
    with only_sub_device(device, second_column(device)):
        with expect_error(RuntimeError, "sub_core_grids is not supported for row-major tensors"):
            ttnn.transpose(input_tensor, -2, -1, sub_core_grids=last_two_columns(device))


@pytest.mark.parametrize("sharded_side", ["input", "output"])
@skip_for_slow_dispatch()
def test_transpose_sub_core_grids_raises_for_sharded(device, sharded_side, expect_error):
    height_sharded = ttnn.create_sharded_memory_config(
        shape=(32, 96),
        core_grid=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))]),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    if sharded_side == "input":
        input_tensor = device_tensor(device, [1, 1, 64, 96], memory_config=height_sharded)
        kwargs = {}
    else:
        input_tensor = device_tensor(device, [1, 1, 64, 96])
        kwargs = {"memory_config": ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG}
    with only_sub_device(device, second_column(device)):
        with expect_error(RuntimeError, "sub_core_grids is not supported for sharded tensors"):
            ttnn.transpose(input_tensor, -2, -1, sub_core_grids=last_two_columns(device), **kwargs)


@skip_for_slow_dispatch()
def test_transpose_sub_core_grids_raises_above_rank_4(device, expect_error):
    input_tensor = device_tensor(device, [1, 2, 2, 64, 96])
    with only_sub_device(device, second_column(device)):
        with expect_error(RuntimeError, "sub_core_grids is not supported above rank 4"):
            ttnn.transpose(input_tensor, -2, -1, sub_core_grids=last_two_columns(device))
