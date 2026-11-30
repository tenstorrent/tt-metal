# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

# Core sets away from the origin, each column spanning all rows of the compute grid.
CORE_SETS = {
    # One range: the last two columns.
    "last_two_columns": lambda grid: [((grid.x - 2, 0), (grid.x - 1, grid.y - 1))],
    # Two ranges, so the work split crosses from one range to the next.
    "two_columns_apart": lambda grid: [
        ((grid.x - 3, 0), (grid.x - 3, grid.y - 1)),
        ((grid.x - 1, 0), (grid.x - 1, grid.y - 1)),
    ],
}

SHAPES = [
    [1, 1, 160, 224],  # 35 tiles or 160 rows
    [3, 91, 67, 77],  # not a multiple of 32
]
DTYPES = [(torch.bfloat16, 3.14), (torch.float32, -1.5), (torch.int32, 7)]


def core_set(device, name):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end)) for start, end in CORE_SETS[name](grid)]
    )


def load_only_sub_device(device, cores):
    # `cores` is the only sub-device, so Metal refuses a program with a kernel on any other core.
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    device.load_sub_device_manager(manager)
    return manager


def unload_sub_device(device, manager):
    device.clear_loaded_sub_device_manager()
    device.remove_sub_device_manager(manager)


def zero_next_output(device, torch_input, layout):
    # DRAM keeps its data between tests, so a page the op skips may already hold the expected fill.
    # Write zeros where the next tensor of this size goes and return that address.
    zeros = ttnn.from_torch(torch.zeros_like(torch_input), layout=layout, device=device)
    address = zeros.buffer_address()
    ttnn.deallocate(zeros)
    return address


@pytest.mark.parametrize("core_set_name", list(CORE_SETS))
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("torch_dtype, fill_value", DTYPES)
@skip_for_slow_dispatch()
def test_full_like_sub_core_grids_on_sub_device(device, core_set_name, shape, layout, torch_dtype, fill_value):
    cores = core_set(device, core_set_name)
    torch_input = torch.zeros(shape, dtype=torch_dtype)
    manager = load_only_sub_device(device, cores)
    try:
        tt_input = ttnn.from_torch(torch_input, layout=layout, device=device)
        address = zero_next_output(device, torch_input, layout)
        tt_output = ttnn.moreh_full_like(tt_input, fill_value, sub_core_grids=cores)
        assert tt_output.buffer_address() == address
        # More pages than the set has cores: without placement the op would use more cores than the set holds.
        assert tt_output.buffer_num_pages() > cores.num_cores()
        assert torch.equal(ttnn.to_torch(tt_output), torch.full_like(torch_input, fill_value))
    finally:
        unload_sub_device(device, manager)


@skip_for_slow_dispatch()
def test_full_like_without_sub_core_grids_is_refused_on_sub_device(device, expect_error):
    # The control for the test above: without placement the op puts kernels on cores in no sub-device.
    manager = load_only_sub_device(device, core_set(device, "last_two_columns"))
    try:
        tt_input = ttnn.from_torch(
            torch.zeros([1, 1, 160, 224], dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device
        )
        with expect_error(RuntimeError, "in no sub-device of the loaded sub-device manager"):
            ttnn.moreh_full_like(tt_input, 1.0)
    finally:
        unload_sub_device(device, manager)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("torch_dtype, fill_value", DTYPES)
@skip_for_slow_dispatch()
def test_full_like_without_sub_core_grids(device, shape, layout, torch_dtype, fill_value):
    torch_input = torch.zeros(shape, dtype=torch_dtype)
    tt_input = ttnn.from_torch(torch_input, layout=layout, device=device)
    address = zero_next_output(device, torch_input, layout)
    tt_output = ttnn.moreh_full_like(tt_input, fill_value)
    assert tt_output.buffer_address() == address
    assert torch.equal(ttnn.to_torch(tt_output), torch.full_like(torch_input, fill_value))


@skip_for_slow_dispatch()
def test_full_like_sub_core_grids_program_cache(device):
    torch_input = torch.zeros([1, 1, 160, 224], dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = torch.full_like(torch_input, 2.0)
    last_two_columns = core_set(device, "last_two_columns")
    added = []
    for cores in [None, last_two_columns, core_set(device, "two_columns_apart"), last_two_columns]:
        address = zero_next_output(device, torch_input, ttnn.TILE_LAYOUT)
        before = device.num_program_cache_entries()
        tt_output = ttnn.moreh_full_like(tt_input, 2.0, sub_core_grids=cores)
        added.append(device.num_program_cache_entries() - before)
        assert tt_output.buffer_address() == address
        assert torch.equal(ttnn.to_torch(tt_output), expected)
    # The placement is part of the cache key: each new placement builds its own program, a repeated one reuses it.
    assert added == [1, 1, 1, 0]


@pytest.mark.parametrize(
    "memory_config",
    [
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))]),
                [64, 64],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
        ttnn.MemoryConfig(
            buffer_type=ttnn.BufferType.L1,
            nd_shard_spec=ttnn.NdShardSpec(
                shard_shape=ttnn.Shape([1, 32, 32]),
                grid=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))]),
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
    ],
    ids=["sharded", "nd_sharded"],
)
@skip_for_slow_dispatch()
def test_full_like_sub_core_grids_sharded_raises(device, memory_config, expect_error):
    tt_input = ttnn.from_torch(torch.zeros([2, 64, 64], dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "sub_core_grids does not support a sharded memory_config"):
        ttnn.moreh_full_like(
            tt_input, 1.0, memory_config=memory_config, sub_core_grids=core_set(device, "last_two_columns")
        )
