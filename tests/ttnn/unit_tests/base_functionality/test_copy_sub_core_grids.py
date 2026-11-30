# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

pytestmark = pytest.mark.use_module_device


def last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


def two_pieces(device):
    # Two separate ranges, so the work splits cross from one range to the next.
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 4, 0), ttnn.CoreCoord(grid.x - 4, 3)),
        }
    )


@contextlib.contextmanager
def sub_devices(device, *cores):
    manager = device.create_sub_device_manager([ttnn.SubDevice([c]) for c in cores], 0)
    device.load_sub_device_manager(manager)
    try:
        yield
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def sub_device_layouts(device, cores):
    # Each layout catches a different misplacement. With `cores` as the only sub-device, Metal refuses any kernel
    # off them ("in no sub-device"). With the rest of the compute grid as another sub-device, it also refuses a
    # circular or dataflow buffer or semaphore that reaches off them, but runs a program that lies wholly on the
    # rest. So the placed tests run under both.
    grid = device.compute_with_storage_grid_size()
    full_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return [(cores,), (full_grid.subtract(cores), cores)]


# Shards sit at the origin, off the placed cores, so a kernel placed on the shard grid would be refused.
ORIGIN_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
TILE_SHARDED = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(ORIGIN_CORES, (32, 544), ttnn.ShardOrientation.ROW_MAJOR),
)
ROW_MAJOR_SHARDED = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(ORIGIN_CORES, (8, 256), ttnn.ShardOrientation.ROW_MAJOR),
)
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
TILE_SHAPE = [1, 1, 256, 544]  # 136 tiles
ROW_MAJOR_SHAPE = [1, 1, 136, 64]  # 136 rows

# layout, shape, input memory config, output memory config (None: the input's own), output dtype.
# The work comes in 136 tiles or rows (64 pieces in the last case), more than the 11 to 20 cores of either placement,
# so without placement the copy would spread past them. 136 also splits unevenly over them, which gives
# SameMemoryConfig two core groups.
CASES = {
    # SameMemoryConfig
    "same_config_tile": (ttnn.TILE_LAYOUT, TILE_SHAPE, DRAM, None, ttnn.bfloat16),
    "same_config_tile_to_float32": (ttnn.TILE_LAYOUT, TILE_SHAPE, DRAM, None, ttnn.float32),
    "same_config_tile_sharded": (ttnn.TILE_LAYOUT, TILE_SHAPE, TILE_SHARDED, None, ttnn.bfloat16),
    "same_config_row_major": (ttnn.ROW_MAJOR_LAYOUT, ROW_MAJOR_SHAPE, DRAM, None, ttnn.bfloat16),
    # DefaultTilized
    "tilized": (ttnn.TILE_LAYOUT, TILE_SHAPE, DRAM, L1, ttnn.bfloat16),
    "tilized_to_float32": (ttnn.TILE_LAYOUT, TILE_SHAPE, DRAM, L1, ttnn.float32),
    "tilized_to_sharded": (ttnn.TILE_LAYOUT, TILE_SHAPE, DRAM, TILE_SHARDED, ttnn.bfloat16),
    # DefaultRowMajor: one unit per row, then 8 rows cut into 64 pieces of 256 elements
    "row_major": (ttnn.ROW_MAJOR_LAYOUT, ROW_MAJOR_SHAPE, DRAM, L1, ttnn.bfloat16),
    "row_major_to_sharded": (ttnn.ROW_MAJOR_LAYOUT, [1, 1, 8, 2048], DRAM, ROW_MAJOR_SHARDED, ttnn.bfloat16),
}

PLACEMENTS = [last_two_columns, two_pieces, None]


@pytest.mark.parametrize("placement", PLACEMENTS, ids=["last_two_columns", "two_pieces", "full_grid"])
@pytest.mark.parametrize("case", list(CASES))
@skip_for_slow_dispatch()
def test_assign_sub_core_grids(device, case, placement):
    layout, shape, input_memory_config, output_memory_config, output_dtype = CASES[case]
    cores = placement(device) if placement else None
    placement_args = {"sub_core_grids": cores} if placement else {}
    # Every copy gets new values, so a tile it misses cannot hold the right value from an earlier copy.
    torch.manual_seed(PLACEMENTS.index(placement))
    for sub_device_cores in sub_device_layouts(device, cores) if placement else [None]:
        inputs = []
        for _ in range(2):  # the second call hits the program cache
            torch_input = torch.randn(shape, dtype=torch.bfloat16)
            input_tensor = ttnn.from_torch(
                torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=input_memory_config
            )
            inputs.append((torch_input, input_tensor))
        with sub_devices(device, *sub_device_cores) if sub_device_cores else contextlib.nullcontext():
            for torch_input, input_tensor in inputs:
                memory_config = input_tensor.memory_config() if output_memory_config is None else output_memory_config
                output = ttnn.assign(input_tensor, memory_config=memory_config, dtype=output_dtype, **placement_args)
                assert output.dtype == output_dtype
                expected = torch_input.float() if output_dtype == ttnn.float32 else torch_input
                assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("output_memory_config", [DRAM, L1], ids=["same_config", "other_config"])
@pytest.mark.parametrize("entry", ["assign_output_tensor", "assign_into", "copy"])
@skip_for_slow_dispatch()
def test_copy_into_preallocated_sub_core_grids(device, entry, output_memory_config):
    torch.manual_seed(0)
    torch_input = torch.randn(TILE_SHAPE, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    cores = last_two_columns(device)
    for sub_device_cores in sub_device_layouts(device, cores):
        output = ttnn.from_torch(
            torch.zeros(TILE_SHAPE, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=output_memory_config,
        )
        with sub_devices(device, *sub_device_cores):
            if entry == "assign_output_tensor":
                result = ttnn.assign(
                    input_tensor, memory_config=output.memory_config(), output_tensor=output, sub_core_grids=cores
                )
            elif entry == "assign_into":
                result = ttnn.assign(input_tensor, output, sub_core_grids=cores)
            else:
                result = ttnn.copy(input_tensor, output, sub_core_grids=cores)
            assert result.buffer_address() == output.buffer_address()
            assert_equal(torch_input, ttnn.to_torch(output))


@pytest.mark.parametrize(
    "sub_device_layout, message", [(0, "in no sub-device"), (1, "single sub-device")], ids=["alone", "beside_rest"]
)
@skip_for_slow_dispatch()
def test_assign_without_placement_is_refused(device, expect_error, sub_device_layout, message):
    # A copy on the full grid is refused under either layout, so the placed tests above would catch a factory that
    # ignores sub_core_grids.
    input_tensor = ttnn.from_torch(
        torch.zeros(TILE_SHAPE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    cores = last_two_columns(device)
    with sub_devices(device, *sub_device_layouts(device, cores)[sub_device_layout]):
        with expect_error(RuntimeError, message):
            ttnn.assign(input_tensor, memory_config=DRAM)
