# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

untilize_force_native = ttnn._ttnn.operations.data_movement.untilize_force_native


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


# One core, which the block factory cannot split over.
def last_core(device):
    grid = device.compute_with_storage_grid_size()
    core = ttnn.CoreCoord(grid.x - 1, grid.y - 1)
    return ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def load_only_sub_device(device, cores):
    # With these cores as the only sub-device, Metal refuses any kernel placed off them.
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    device.load_sub_device_manager(manager)
    return manager


def unload(device, manager):
    device.clear_loaded_sub_device_manager()
    device.remove_sub_device_manager(manager)


def random_values(shape, dtype=ttnn.bfloat16):
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


# Call before loading a sub-device manager: from_torch may tilize on the device, at the origin.
def device_tensor(device, values, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


# Without placement the op starts at core (0, 0), outside the cores under test, and most shapes need more cores
# than two columns hold. The ids name the path each shape takes with sub_core_grids of two or more cores. On one
# core, the multi-core and block shapes take the single-core factory instead.
SHAPES = [
    [1, 1, 32, 4096],
    [1, 1, 2112, 256],
    [2, 3, 320, 256],
    [1, 1, 4096, 1024],
    [1, 1, 64, 4096],
    [1, 1, 64, 32768],
    [1, 1, 1280, 8192],
    [1, 1, 2000, 250],
    [2, 1, 3, 320, 256],
]
SHAPE_IDS = [
    "one_tile_row",  # the sub-core-grid factory
    "rows_with_cliff",  # rows split over the cores, the last core takes fewer
    "batched_rows",
    "embedding_table",
    "wide_rows",  # the block factory, picked for the row width
    "row_over_l1",  # the block factory, because a row does not fit in L1
    "row_over_half_l1",  # the single-core factory, because a row's buffers need over half of L1
    "padded",  # untilize_with_unpadding
    "rank_5",  # viewed as 4D and back
]


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("make_cores", [last_two_columns, two_separate_columns, last_core], ids=lambda f: f.__name__)
@skip_for_slow_dispatch()
def test_untilize_sub_core_grids(device, expect_error, shape, make_cores):
    torch.manual_seed(0)
    values = random_values(shape)
    input_tensor = device_tensor(device, values)
    cores = make_cores(device)
    manager = load_only_sub_device(device, cores)
    try:
        with expect_error(RuntimeError, "in no sub-device"):
            ttnn.untilize(input_tensor)
        output = ttnn.untilize(input_tensor, sub_core_grids=cores)
        assert_equal(values, ttnn.to_torch(output))
    finally:
        unload(device, manager)


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32])
@skip_for_slow_dispatch()
def test_untilize_sub_core_grids_dtypes(device, memory_config, dtype):
    torch.manual_seed(0)
    values = random_values([1, 1, 2112, 256], dtype)
    input_tensor = device_tensor(device, values, dtype=dtype, memory_config=memory_config)
    cores = last_two_columns(device)
    manager = load_only_sub_device(device, cores)
    try:
        output = ttnn.untilize(input_tensor, memory_config=memory_config, sub_core_grids=cores)
        assert_equal(values, ttnn.to_torch(output))
    finally:
        unload(device, manager)


# With runtime_rows each core of sub_core_grids derives its rows on the device, so one program serves both heights.
@skip_for_slow_dispatch()
def test_untilize_sub_core_grids_runtime_rows(device):
    torch.manual_seed(0)
    all_values = [random_values(shape) for shape in ([1, 1, 2112, 256], [1, 1, 1024, 256])]
    input_tensors = [device_tensor(device, values) for values in all_values]
    cores = last_two_columns(device)
    manager = load_only_sub_device(device, cores)
    try:
        for values, input_tensor in zip(all_values, input_tensors):
            output = untilize_force_native(input_tensor, sub_core_grids=cores, runtime_rows=True)
            assert_equal(values, ttnn.to_torch(output))
    finally:
        unload(device, manager)


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
@skip_for_slow_dispatch()
def test_untilize_without_sub_core_grids(device, shape):
    torch.manual_seed(0)
    values = random_values(shape)
    output = ttnn.untilize(device_tensor(device, values))
    assert_equal(values, ttnn.to_torch(output))


def origin_cores():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])


def height_sharded_on_origin():
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(origin_cores(), [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )


# Each case runs with only the last two columns loaded, so a program launched before the refusal would fail with
# Metal's error instead. The rank 5 input would otherwise be resharded on the origin cores to view it as 4D.
@pytest.mark.parametrize(
    "case, message",
    [
        ("sharded_input", "Input memory layout must be interleaved"),
        ("rank_5_sharded_input", "Input memory layout must be interleaved"),
        ("sharded_output", "Output memory layout must be interleaved"),
        ("single_core", "use_multicore"),
        ("no_cores", "sub_core_grids must name at least one core"),
        ("no_cores_padded", "sub_core_grids must name at least one core"),
    ],
)
@skip_for_slow_dispatch()
def test_untilize_sub_core_grids_raises(device, expect_error, case, message):
    torch.manual_seed(0)
    cores = last_two_columns(device)
    kwargs = {"sub_core_grids": cores}
    if case == "sharded_input":
        input_tensor = device_tensor(device, random_values([1, 1, 128, 64]), memory_config=height_sharded_on_origin())
    elif case == "rank_5_sharded_input":
        # Each shard spans two batches, so it has no 2D shard spec and stays ND sharded.
        shape = [2, 2, 1, 64, 64]
        spec = ttnn.TensorSpec(
            shape=shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
        ).sharded(ttnn.Shape([1, 2, 1, 32, 64]), origin_cores(), orientation=ttnn.ShardOrientation.ROW_MAJOR)
        input_tensor = ttnn.from_torch(random_values(shape), spec=spec, device=device)
    elif case == "no_cores_padded":
        # A padded input goes to untilize_with_unpadding, which has no check of its own for an empty set.
        input_tensor = device_tensor(device, random_values([1, 1, 100, 64]))
    else:
        input_tensor = device_tensor(device, random_values([1, 1, 128, 64]))
    if case == "sharded_output":
        kwargs["memory_config"] = height_sharded_on_origin()
    elif case == "single_core":
        kwargs["use_multicore"] = False
    elif case in ("no_cores", "no_cores_padded"):
        kwargs["sub_core_grids"] = ttnn.CoreRangeSet([])
    manager = load_only_sub_device(device, cores)
    try:
        with expect_error(RuntimeError, message):
            ttnn.untilize(input_tensor, **kwargs)
    finally:
        unload(device, manager)
