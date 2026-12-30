# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import os
from pathlib import Path

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input
from tests.ttnn.unit_tests.base_functionality.test_narrow import assert_quality


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.int32])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 256, 512]])
def test_untilize_single_core_interleaved_to_interleaved(device, dtype, tensor_shape):
    torch.manual_seed(42)
    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Output memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    if dtype == ttnn.int32:
        input_torch_tensor = torch.randint(-1000, 1000, tensor_shape, dtype=torch.int32)
    else:
        input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    if dtype == ttnn.int32:
        assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))
    else:
        assert_quality(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 256, 512]])
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_single_core_interleaved_to_sharded(
    device,
    dtype,
    tensor_shape,
    output_memory_layout,
    output_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Output memory config
    output_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[32, 256]])
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            32,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
        ],
        [
            32,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 7))}),
        ],
    ],
)
def test_untilize_single_core_interleaved_to_sharded_writer_kernel_tensor_addrgen_test(
    device,
    dtype,
    tensor_shape,
    output_memory_layout,
    output_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    """
    This test tests the single-core equivalent case that caused the failure solved in PR #35686.
    The old single core writer kernel using the ShardedAddrGen API gives an incorrect output on this test case, whereas TensorAccessor gives the right output.

    """
    if output_memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        pytest.skip(
            "Width sharded case results in shard with width < tile width, which is not supported in single core implementation."
        )

    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    # below formula assumes the CoreRangeSet is not disjoint
    block_grid_size = block_shard_core_grid.bounding_box().grid_size()
    if output_shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.y,
            tensor_width // block_grid_size.x,
        )
    else:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.x,
            tensor_width // block_grid_size.y,
        )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Output memory config
    output_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)
    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 256, 512]])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_single_core_sharded_to_interleaved(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_shard_memory_layout = shard_memory_layout_map[input_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Output memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 256, 512]])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_single_core_sharded_to_sharded(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    input_shard_orientation,
    output_memory_layout,
    output_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_shard_memory_layout = shard_memory_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
@pytest.mark.parametrize("tensor_shape", [[1, 1, 512, 512]])
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize("output_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.INTERLEAVED,
    ],
)
def test_untilize_single_core_buffer_type_variations(
    device,
    dtype,
    tensor_shape,
    input_buffer_type,
    output_buffer_type,
    input_memory_layout,
    output_memory_layout,
):
    height_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        (128, 512),
        ttnn.ShardOrientation.ROW_MAJOR,
    )

    # Input memory config
    if input_memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        input_memory_config = ttnn.MemoryConfig(input_memory_layout, input_buffer_type)
    else:
        input_memory_config = ttnn.MemoryConfig(input_memory_layout, input_buffer_type, height_shard_spec)

    # Output memory config
    if output_memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        output_memory_config = ttnn.MemoryConfig(output_memory_layout, output_buffer_type)
    else:
        output_memory_config = ttnn.MemoryConfig(output_memory_layout, output_buffer_type, height_shard_spec)

    # Test
    if dtype == ttnn.bfloat16:
        input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    else:
        input_torch_tensor = torch.randint(-(2 ** (30)), 2 ** (30) - 1, tensor_shape, dtype=torch.int32)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape",
    [
        [2, 256, 512],
        [4128, 512],  # multiple blocks per core and a cliff core
    ],
)
def test_untilize_multi_core_interleaved_to_interleaved(device, dtype, tensor_shape):
    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Output memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_quality(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


# The two helpers below copy C++ heuristics and must stay in sync with them, or the shapes the tests pick stop
# being the ones that used to fall back to a single core (the tests would still pass, but no longer fail on the
# old code):
#   - _untilize_block_size: compute_ncores_wh / closest_square_larger_than_b in work_split_tilize.hpp.
#   - _untilize_falls_back_to_single_core: the threshold_row_block check in
#     UntilizeDeviceOperation::select_program_factory and compute_ncores in work_split_tilize.hpp.
def _untilize_block_size(grid_area, nblocks, width_tiles, height_tiles):
    """The unconstrained block size compute_ncores_wh picks, in tiles per side."""
    nblocks_per_core = math.ceil(nblocks / grid_area)
    num_blocks = lambda size: math.ceil(width_tiles / size) * math.ceil(height_tiles / size)
    size = math.isqrt(nblocks_per_core)
    if size * size != nblocks_per_core or num_blocks(size) >= grid_area:
        size = next((c for c in range(size + 1, width_tiles * height_tiles + 1) if num_blocks(c) < grid_area), 1)
    return size


def _untilize_falls_back_to_single_core(grid_area, height_tiles, width_tiles, batch=1):
    # `height_tiles` is the physical tile-row count (batch included), which is what num_tiles_per_col and
    # compute_ncores use; the block count for compute_ncores_wh only covers the last two dims, so it leaves the
    # batch out.
    def ncores(nblocks):
        return math.ceil(nblocks / math.ceil(nblocks / grid_area))

    def ncores_wh(nblocks):
        size = _untilize_block_size(grid_area, nblocks, width_tiles, height_tiles)
        return math.ceil(width_tiles / size) * math.ceil(height_tiles / size)

    if width_tiles > 32 and (height_tiles > 32 or width_tiles > height_tiles):
        if ncores(height_tiles) < ncores_wh(width_tiles * (height_tiles // batch)):
            return False
    return height_tiles > 1


# Widths whose rows don't fit in a CB, so untilize falls back to a single core.
# `batch` > 1 makes the input rank 3, which also covers the block factory's third_dim loop.
@pytest.mark.parametrize(
    "dtype, width, batch",
    [
        (ttnn.bfloat16, 7168, 1),
        (ttnn.float32, 4096, 1),
        (ttnn.bfloat8_b, 12288, 1),
        (ttnn.int32, 4096, 1),
        (ttnn.bfloat16, 8192, 3),
    ],
)
def test_untilize_multi_core_interleaved_wide_rows(device, dtype, width, batch):
    # The single-core fallback only happens when a whole row of tiles doesn't fit in a CB (get_pf_type:
    # half of L1 split over one input and one output CB, minus the allocator base). The bound below uses
    # the worker L1 size, which is not the same L1 size get_pf_type uses, and ignores the base, so it can
    # overestimate the capacity. It is only used to skip when the row clearly fits, e.g. on Quasar, whose
    # larger L1 takes the default multi-core factory here instead.
    tile_bytes = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.int32: 4096, ttnn.bfloat8_b: 1088}[dtype]
    max_tiles_per_cb = ttnn._ttnn.reports.get_device_info(device).worker_l1_size // 2 // (2 * tile_bytes)
    if width // 32 <= max_tiles_per_cb:
        pytest.skip(f"a row of {width // 32} tiles fits in L1 on this device, so there is no single-core fallback")

    grid = device.compute_with_storage_grid_size()
    heights = range(1024 if batch > 1 else 2048, 8192 + 1, 64)
    fallback = [
        h for h in heights if _untilize_falls_back_to_single_core(grid.x * grid.y, batch * h // 32, width // 32, batch)
    ]
    block = [h for h in heights if h not in fallback]
    assert fallback, f"no row count in {heights} falls back to a single core on a {grid.x}x{grid.y} grid"

    torch_dtype = {ttnn.float32: torch.float32, ttnn.int32: torch.int32}.get(dtype, torch.bfloat16)
    # fallback[0] - 7 has a partial last tile row. ttnn.untilize sends a padded interleaved input to
    # untilize_with_unpadding instead of this prim, so it is only checked for a bit-exact tail.
    for height in fallback[:3] + block[:1] + [fallback[0] - 7]:
        shape = [batch, height, width] if batch > 1 else [height, width]
        if dtype == ttnn.int32:
            input_torch_tensor = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch_dtype)
        else:
            input_torch_tensor = torch.randn(shape, dtype=torch_dtype)
        input_ttnn_tensor = ttnn.from_torch(
            input_torch_tensor,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Pin the native prim so the codegen routing can't mask the factory choice, and check the
        # factory it picks: the old single-core fallback also gives bit-exact output.
        if height % 32 == 0:
            factories = _untilize_native_factories(input_ttnn_tensor)
            assert factories == [
                "ttnn::prim::UntilizeMultiCoreBlockProgramFactory"
            ], f"{shape} selected {factories}, expected the block factory"

        ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True)
        if dtype == ttnn.bfloat8_b:
            # bfloat8_b is lossy and untilize emits bfloat16 for it.
            assert_quality(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)
        else:
            assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


def _untilize_native_factories(input_tensor):
    # try/finally so a failing captured call can't leave capture active for the rest of the session.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        ttnn._ttnn.operations.data_movement.untilize_force_native(
            input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True
        )
    finally:
        captured_graph = ttnn.graph.end_graph_capture()
    return [
        node["params"]["program_factory_type"]
        for node in captured_graph
        if node.get("node_type") == "function_start" and "program_factory_type" in node.get("params", {})
    ]


def test_untilize_multi_core_interleaved_wide_rows_program_cache(device):
    """A formerly single-core shape now takes the block factory, whose split depends on the L1 free at
    dispatch. Repeating the call must hit the cache, and shrinking free L1 until the block no longer fits must
    miss it (a stale hit would replay a plan sized for the old L1)."""
    dtype, width = ttnn.bfloat16, 7168
    tile_bytes = 2048
    info = ttnn._ttnn.reports.get_device_info(device)
    if width // 32 <= info.worker_l1_size // 2 // (2 * tile_bytes):
        pytest.skip(f"a row of {width // 32} tiles fits in L1 on this device, so there is no single-core fallback")

    grid = device.compute_with_storage_grid_size()
    grid_area = grid.x * grid.y
    height = next(
        (h for h in range(2048, 8192 + 1, 64) if _untilize_falls_back_to_single_core(grid_area, h // 32, width // 32)),
        None,
    )
    assert height is not None, f"no row count falls back to a single core on a {grid.x}x{grid.y} grid"

    device.enable_program_cache()
    device.clear_program_cache()
    native = ttnn._ttnn.operations.data_movement.untilize_force_native
    torch_input = torch.randn([height, width], dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    assert _untilize_native_factories(input_tensor) == ["ttnn::prim::UntilizeMultiCoreBlockProgramFactory"]

    outputs = [native(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True)]
    entries = device.num_program_cache_entries()
    outputs.append(native(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True))
    assert device.num_program_cache_entries() == entries, "the same shape and free L1 must hit the cache"

    # Fill L1 from the top until the block-size limit (free L1 over one input and one output tile, as in
    # block_split_inputs / available_program_l1_capacity) is half the block the split wants, so the plan
    # switches to the L1-limited sub-block split.
    block_size = _untilize_block_size(grid_area, width // 32 * height // 32, width // 32, height // 32)
    lowest_occupied = device.lowest_occupied_compute_l1_address() or info.worker_l1_size
    free_l1 = min(lowest_occupied - info.address_at_first_l1_cb_buffer, info.l1_bank_size)
    target_free_l1 = (block_size // 2) * 2 * tile_bytes
    assert free_l1 > target_free_l1, f"free L1 {free_l1} is already at or below {target_free_l1}"
    tiles_per_bank = math.ceil((free_l1 - target_free_l1) / tile_bytes)
    l1_filler = ttnn.allocate_tensor_on_device(
        ttnn.Shape([32, 32 * tiles_per_bank * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )
    try:
        assert _untilize_native_factories(input_tensor) == ["ttnn::prim::UntilizeMultiCoreBlockProgramFactory"]
        outputs.append(native(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True))
        assert device.num_program_cache_entries() == entries + 1, "a different L1 fit must miss the cache"
    finally:
        l1_filler.deallocate()

    for output in outputs:
        assert_equal(torch_input, ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape",
    [
        [2, 256, 512],
        [4128, 512],  # multiple blocks per core and a cliff core
        [32, 256],  # used in deepseek before MoE Gate (bfloat16, height sharded on 32 cores)
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
        [
            32,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
        ],
    ],
)
def test_untilize_multi_core_interleaved_to_sharded(
    device,
    dtype,
    tensor_shape,
    output_memory_layout,
    output_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    # below formula assumes the CoreRangeSet is not disjoint
    block_grid_size = block_shard_core_grid.bounding_box().grid_size()
    if output_shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.y,
            tensor_width // block_grid_size.x,
        )
    else:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.x,
            tensor_width // block_grid_size.y,
        )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Output memory config
    input_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[160, 160]])
@pytest.mark.parametrize(
    "output_memory_layout, output_shard_shape, output_shard_core_grid",
    [
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ),
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
        ),
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))}),
        ),
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 3))}),
        ),
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ),
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
def test_untilize_multi_core_interleaved_to_uneven_sharded(
    device,
    dtype,
    tensor_shape,
    output_memory_layout,
    output_shard_shape,
    output_shard_core_grid,
    output_shard_orientation,
):
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    output_shard_spec = ttnn.ShardSpec(output_shard_core_grid, output_shard_shape, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 160, 160]])
@pytest.mark.parametrize(
    "output_nd_shard_shape, output_shard_core_grid",
    [
        (
            ttnn.Shape([3, 64, 64]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ),
        (
            ttnn.Shape([5, 64, 160]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
        ),
        (
            ttnn.Shape([3, 160, 64]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))}),
        ),
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
def test_untilize_multi_core_interleaved_to_uneven_nd_sharded(
    device,
    dtype,
    tensor_shape,
    output_nd_shard_shape,
    output_shard_core_grid,
    output_shard_orientation,
):
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_nd_shard_shape, grid=output_shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape",
    [
        [2, 256, 512],
        [4, 4, 256, 512],
    ],
)
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_multi_core_sharded_to_interleaved(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_shard_memory_layout = shard_memory_layout_map[input_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Output memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[160, 160]])
@pytest.mark.parametrize(
    "input_memory_layout, input_shard_shape, input_shard_core_grid",
    [
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (128, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
def test_untilize_multi_core_sharded_to_interleaved_uneven_input_shard_spec(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    input_shard_shape,
    input_shard_core_grid,
    input_shard_orientation,
):
    # Input Memory config
    input_shard_spec = ttnn.ShardSpec(input_shard_core_grid, input_shard_shape, input_shard_orientation)
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 128, 512]])
@pytest.mark.parametrize(
    "input_memory_layout, output_memory_layout",
    [
        [ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.WIDTH_SHARDED],
        [ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED],
        [ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.TensorMemoryLayout.HEIGHT_SHARDED],
        [ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED],
        [ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.TensorMemoryLayout.HEIGHT_SHARDED],
        [ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.TensorMemoryLayout.WIDTH_SHARDED],
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_multi_core_sharded_to_sharded_different_shard_types(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    output_memory_layout,
    input_shard_orientation,
    output_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_shard_memory_layout = shard_memory_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[160, 160]])
@pytest.mark.parametrize(
    "input_memory_layout, input_shard_shape, input_shard_core_grid, output_memory_layout, output_shard_shape, output_shard_core_grid",
    [
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (32, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (32, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (32, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (128, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (32, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (128, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 48),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (64, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        ],
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_untilize_multi_core_sharded_to_sharded_different_shard_types_uneven_input_shard_spec(
    device,
    dtype,
    tensor_shape,
    input_memory_layout,
    input_shard_shape,
    input_shard_core_grid,
    output_memory_layout,
    output_shard_shape,
    output_shard_core_grid,
    input_shard_orientation,
    output_shard_orientation,
):
    # Input Memory config
    input_shard_spec = ttnn.ShardSpec(input_shard_core_grid, input_shard_shape, input_shard_orientation)
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(output_shard_core_grid, output_shard_shape, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 128, 512]])
@pytest.mark.parametrize(
    "memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize(
    "input_num_shard_cores, input_standard_shard_core_grid, input_block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
@pytest.mark.parametrize(
    "output_num_shard_cores, output_standard_shard_core_grid, output_block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_multi_core_sharded_to_sharded_same_shard_type_different_shard_spec(
    device,
    dtype,
    tensor_shape,
    memory_layout,
    input_shard_orientation,
    output_shard_orientation,
    input_num_shard_cores,
    input_standard_shard_core_grid,
    input_block_shard_core_grid,
    output_num_shard_cores,
    output_standard_shard_core_grid,
    output_block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Input Shard shapes
    input_height_sharded_shard_shape = (tensor_height // input_num_shard_cores, tensor_width)
    input_width_sharded_shard_shape = (tensor_height, tensor_width // input_num_shard_cores)
    input_block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(input_num_shard_cores)),
        tensor_width // int(math.sqrt(input_num_shard_cores)),
    )

    # Input Shard shapes
    output_height_sharded_shard_shape = (tensor_height // output_num_shard_cores, tensor_width)
    output_width_sharded_shard_shape = (tensor_height, tensor_width // output_num_shard_cores)
    output_block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(output_num_shard_cores)),
        tensor_width // int(math.sqrt(output_num_shard_cores)),
    )

    # Input Shard Memory Layout Map
    input_shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": input_standard_shard_core_grid,
            "shard_shape": input_height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": input_standard_shard_core_grid,
            "shard_shape": input_width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": input_block_shard_core_grid,
            "shard_shape": input_block_sharded_shard_shape,
        },
    }

    # Output Shard Memory Layout Map
    output_shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": output_standard_shard_core_grid,
            "shard_shape": output_height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": output_standard_shard_core_grid,
            "shard_shape": output_width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": output_block_shard_core_grid,
            "shard_shape": output_block_sharded_shard_shape,
        },
    }

    # Input memory config
    input_shard_memory_layout = input_shard_memory_layout_map[memory_layout]
    input_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_shard_memory_layout = output_shard_memory_layout_map[memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[160, 160]])
@pytest.mark.parametrize(
    "memory_layout, input_shard_shape, input_shard_core_grid, output_shard_shape, output_shard_core_grid",
    [
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            (32, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            (160, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 4))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (128, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            (32, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 4))}),
        ],
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_untilize_multi_core_sharded_to_sharded_same_shard_type_different_shard_spec_uneven_input_shard_spec(
    device,
    dtype,
    tensor_shape,
    memory_layout,
    input_shard_shape,
    input_shard_core_grid,
    output_shard_shape,
    output_shard_core_grid,
    input_shard_orientation,
    output_shard_orientation,
):
    # Input Memory config
    input_shard_spec = ttnn.ShardSpec(input_shard_core_grid, input_shard_shape, input_shard_orientation)
    input_memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(output_shard_core_grid, output_shard_shape, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, output_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 128, 512]])
@pytest.mark.parametrize(
    "memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ],
    ],
)
def test_untilize_multi_core_sharded_to_sharded_same_shard_type_and_shard_spec(
    device,
    dtype,
    tensor_shape,
    memory_layout,
    shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    # This test targets a special case implementation for when
    # the input and output shard types and shard specs are identical

    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Memory config
    shard_memory_layout = shard_memory_layout_map[memory_layout]
    shard_spec = ttnn.ShardSpec(
        shard_memory_layout["shard_grid"], shard_memory_layout["shard_shape"], shard_orientation
    )
    memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[160, 160]])
@pytest.mark.parametrize(
    "memory_layout, shard_shape, shard_core_grid",
    [
        [
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 160),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ],
        [
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (160, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ],
        [
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (128, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_untilize_multi_core_sharded_to_sharded_same_shard_type_and_shard_spec_uneven_shard_spec(
    device,
    dtype,
    tensor_shape,
    memory_layout,
    shard_shape,
    shard_core_grid,
    shard_orientation,
):
    # This test targets a special case implementation for when
    # the input and output shard types and shard specs are identical

    # Memory config
    shard_spec = ttnn.ShardSpec(shard_core_grid, shard_shape, shard_orientation)
    memory_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[1, 1, 512, 512]])
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize("output_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.INTERLEAVED,
    ],
)
def test_untilize_multi_core_buffer_type_variations(
    device,
    dtype,
    tensor_shape,
    input_buffer_type,
    output_buffer_type,
    input_memory_layout,
    output_memory_layout,
):
    height_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        (128, 512),
        ttnn.ShardOrientation.ROW_MAJOR,
    )

    # Input memory config
    if input_memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        input_memory_config = ttnn.MemoryConfig(input_memory_layout, input_buffer_type)
    else:
        input_memory_config = ttnn.MemoryConfig(input_memory_layout, input_buffer_type, height_shard_spec)

    # Output memory config
    if output_memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        output_memory_config = ttnn.MemoryConfig(output_memory_layout, output_buffer_type)
    else:
        output_memory_config = ttnn.MemoryConfig(output_memory_layout, output_buffer_type, height_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize(
    "tensor_shape",
    [[32, 32], [1, 1, 128, 128], [32, 64, 64], [32, 32, 32, 32]],
)
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize("output_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
def test_untilize_fp32(device, tensor_shape, input_buffer_type, output_buffer_type):
    torch.manual_seed(42)

    torch_tensor = torch.rand(tensor_shape, dtype=torch.float32)

    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_buffer_type)
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, output_buffer_type)

    tile_tensor = ttnn.from_torch(
        torch_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=input_memory_config
    )
    untilized = ttnn.untilize(tile_tensor, memory_config=output_memory_config)
    result = ttnn.to_torch(untilized)

    assert_equal(result, torch_tensor)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("use_multicore", [True, False])
@pytest.mark.parametrize(
    "shape_pairs",
    [
        # Pairs of shapes with same volume but different dimensions
        # These would cause hash collisions if only volume is used in hash
        ([[1, 256, 128], [1, 128, 256]], 32768),  # 8x4 tiles vs 4x8 tiles
        ([[1, 320, 128], [1, 128, 320]], 40960),  # 10x4 tiles vs 4x10 tiles
        ([[1, 4, 128, 128], [1, 2, 128, 256]], 65536),  # 4D tensors with same volume
        ([[1, 8, 128, 64], [1, 4, 64, 256]], 65536),  # Different 4D arrangements
    ],
)
def test_untilize_same_volume_different_shapes(device, dtype, use_multicore, shape_pairs):
    """
    Regression test for program cache hash collision issue.

    This test verifies that tensors with the same volume but different shapes
    are correctly handled by untilize without hash collisions in the program cache.

    The bug was that compute_program_hash() used input_shape.volume() instead of
    the full shape, causing tensors like (1, 256, 128) and (1, 128, 256) to have
    the same hash and incorrectly share cached programs.
    """
    shapes, expected_volume = shape_pairs

    # Verify test setup - shapes should have same volume
    for shape in shapes:
        volume = 1
        for dim in shape:
            volume *= dim
        assert volume == expected_volume, f"Shape {shape} has volume {volume}, expected {expected_volume}"

    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    # Run untilize on all shapes in sequence to trigger potential cache reuse issues
    for shape in shapes:
        torch.manual_seed(42)
        input_torch_tensor = torch.randn(shape, dtype=torch.bfloat16)

        input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)

        ttnn_output_tensor = ttnn.untilize(
            input_ttnn_tensor, memory_config=output_memory_config, use_multicore=use_multicore
        )

        assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape, output_nd_shard_shape", [([2, 2, 256, 512], [2, 64, 64])])
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "standard_shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
            }
        ),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
    ],
)
def test_untilize_single_core_interleaved_to_nd_sharded(
    device,
    dtype,
    tensor_shape,
    output_nd_shard_shape,
    output_shard_orientation,
    standard_shard_core_grid,
):
    # Output ND shard shape
    output_nd_shard_shape = ttnn.Shape(output_nd_shard_shape)

    # Output ND shard spec and memory config
    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_nd_shard_shape, grid=standard_shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    # Input memory config (interleaved)
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)
    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape, output_nd_shard_shape", [([2, 2, 256, 512], [2, 64, 64])])
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ),
    ],
)
def test_untilize_single_core_legacy_sharded_to_nd_sharded(
    device,
    dtype,
    tensor_shape,
    output_nd_shard_shape,
    output_shard_orientation,
    input_memory_layout,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Input shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    input_shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config (legacy sharded)
    input_shard_memory_layout = input_shard_memory_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"],
        input_shard_memory_layout["shard_shape"],
        input_shard_orientation,
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    # Output ND shard spec and memory config
    output_nd_shard_shape = ttnn.Shape(output_nd_shard_shape)
    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_nd_shard_shape, grid=standard_shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 2, 256, 512]])
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize(
    "input_nd_shard_shape, output_nd_shard_shape",
    [
        (ttnn.Shape([2, 128, 64]), ttnn.Shape([2, 64, 64])),
        (ttnn.Shape([2, 64, 64]), ttnn.Shape([2, 64, 64])),
    ],
)
@pytest.mark.parametrize(
    "standard_shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
    ],
)
def test_untilize_single_core_nd_sharded_to_nd_sharded(
    device,
    dtype,
    tensor_shape,
    input_shard_orientation,
    output_shard_orientation,
    input_nd_shard_shape,
    output_nd_shard_shape,
    standard_shard_core_grid,
):
    torch.manual_seed(0)

    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_nd_shard_shape, grid=standard_shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_nd_shard_shape, grid=standard_shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape, input_nd_shard_shape", [([2, 2, 256, 512], [2, 64, 64])])
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
    ],
)
def test_untilize_single_core_nd_sharded_to_legacy_sharded(
    device,
    dtype,
    tensor_shape,
    input_nd_shard_shape,
    input_shard_orientation,
    output_shard_orientation,
    output_memory_layout,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    torch.manual_seed(0)

    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Input ND shard spec
    input_nd_shard_shape = ttnn.Shape(input_nd_shard_shape)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_nd_shard_shape, grid=standard_shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    # Output legacy shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_grid_size = block_shard_core_grid.bounding_box().grid_size()
    if output_shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.y,
            tensor_width // block_grid_size.x,
        )
    else:
        block_sharded_shard_shape = (
            tensor_height // block_grid_size.x,
            tensor_width // block_grid_size.y,
        )

    output_shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    shard_info = output_shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(shard_info["shard_grid"], shard_info["shard_shape"], output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    ttnn_output_tensor = ttnn.untilize(
        input_ttnn_tensor,
        memory_config=output_memory_config,
        use_multicore=False,
    )
    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape, input_nd_shard_shape", [([2, 2, 256, 512], [2, 64, 64])])
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
def test_untilize_single_core_nd_sharded_to_interleaved(
    device,
    dtype,
    tensor_shape,
    input_nd_shard_shape,
    input_shard_orientation,
):
    torch.manual_seed(0)

    # Input ND shard spec
    standard_shard_core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    input_nd_shard_shape = ttnn.Shape(input_nd_shard_shape)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_nd_shard_shape, grid=standard_shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    # Output interleaved memory config
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=False)
    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape",
    [
        [2, 256, 512],
        [4128, 512],  # multiple blocks per core and a cliff core
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, shard_core_grid",
    [
        [
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        ],
        [
            16,
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
                }
            ),
        ],
    ],
)
@pytest.mark.parametrize("use_legacy_2D_shard_style", [True, False])
def test_untilize_multi_core_interleaved_to_nd_sharded(
    device,
    dtype,
    tensor_shape,
    output_shard_orientation,
    num_shard_cores,
    shard_core_grid,
    use_legacy_2D_shard_style,
):
    # Input memory config
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    if use_legacy_2D_shard_style:
        num_tensor_dims = len(tensor_shape)
        tensor_height = 1
        for i in range(num_tensor_dims - 1):
            tensor_height *= tensor_shape[i]
        tensor_width = tensor_shape[num_tensor_dims - 1]
        # ND shard shape (2D slice)
        nd_shard_shape = ttnn.Shape(
            [
                tensor_height // int(math.sqrt(num_shard_cores)),
                tensor_width // int(math.sqrt(num_shard_cores)),
            ]
        )
        # Output memory config with ND shard spec
        nd_shard_spec = ttnn.NdShardSpec(
            shard_shape=nd_shard_shape, grid=shard_core_grid, orientation=output_shard_orientation
        )

    else:
        # Output memory config with ND shard spec built via sharded_across_dims
        shard_dims = list(range(len(tensor_shape) - 2, len(tensor_shape)))  # shard last two dims
        tensor_spec = ttnn.TensorSpec(
            shape=tensor_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
        ).sharded_across_dims(shard_dims, shard_core_grid, output_shard_orientation)
        nd_shard_spec = tensor_spec.memory_config.nd_shard_spec
        assert nd_shard_spec is not None
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    # Test
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)
    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape",
    [
        [2, 64, 64],
        [1, 64, 64],
        [2, 32, 32],
        [2, 256, 512],
        [4, 4, 256, 512],
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
        ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 2), ttnn.CoreCoord(7, 2)),
            }
        ),
    ],
)
def test_untilize_multi_core_nd_sharded_to_interleaved(
    device,
    dtype,
    tensor_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    # Build an ND shard spec by sharding the last two dimensions across the grid
    shard_dims = list(range(len(tensor_shape) - 2, len(tensor_shape)))
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
    ).sharded_across_dims(shard_dims, shard_core_grid, input_shard_orientation)
    nd_shard_spec = tensor_spec.memory_config.nd_shard_spec
    assert nd_shard_spec is not None

    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    try:
        input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)
    except Exception as e:
        pytest.xfail(f"from_torch failed while building sharded tensor: {e}")
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape",
    [
        ([3, 128, 160], ttnn.Shape([2, 64, 64])),
        ([3, 160, 160], ttnn.Shape([2, 64, 64])),
        ([3, 192, 160], ttnn.Shape([2, 64, 64])),
        ([3, 192, 128], ttnn.Shape([2, 64, 64])),
        ([4, 128, 160], ttnn.Shape([3, 96, 96])),
        ([2, 4, 128, 160], ttnn.Shape([2, 3, 96, 96])),
        ([3, 160, 160], ttnn.Shape([3, 96, 96])),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
    ],
)
def test_untilize_multi_core_nd_shard_to_interleaved_uneven_input_shard_spec(
    device,
    dtype,
    tensor_shape,
    shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
    ).sharded(shard_shape, shard_core_grid, orientation=input_shard_orientation)

    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([3, 96, 96]),
    ],
)
@pytest.mark.parametrize(
    "output_shard_shape",
    [
        ttnn.Shape([2, 64, 64]),
        ttnn.Shape([2, 96, 96]),  # The following tests are for output unevenly sharded case
        ttnn.Shape([5, 96, 96]),
        ttnn.Shape([3, 20, 40]),
        ttnn.Shape([5, 20, 40]),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
    ],
)
def test_untilize_multicore_nd_shard_to_nd_shard_spec_different_shard_specs(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([96, 96]),
    ],
)
@pytest.mark.parametrize(
    "output_shard_shape",
    [
        ttnn.Shape([2, 64, 64]),
        ttnn.Shape([2, 96, 96]),  # The following tests are for output unevenly sharded case
        ttnn.Shape([5, 96, 96]),
        ttnn.Shape([3, 20, 40]),
        ttnn.Shape([5, 20, 40]),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 5))}),
    ],
)
def test_untilize_multicore_nd_shard_to_nd_shard_spec_grid_2d_input_to_round_robin_1d_output(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape,
        grid=shard_core_grid,
        orientation=input_shard_orientation,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.GRID_2D,
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([96, 96]),
    ],
)
@pytest.mark.parametrize(
    "output_shard_shape",
    [
        ttnn.Shape([160, 40]),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 5))}),
    ],
)
def test_untilize_multicore_nd_shard_to_nd_shard_spec_different_shard_specs_grid_2d_input_to_grid_2d_output(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape,
        grid=shard_core_grid,
        orientation=input_shard_orientation,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.GRID_2D,
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape,
        grid=shard_core_grid,
        orientation=input_shard_orientation,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.GRID_2D,
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([3, 96, 96]),
    ],
)
@pytest.mark.parametrize(
    "output_shard_shape",
    [
        ttnn.Shape([160, 40]),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 5))}),
    ],
)
def test_untilize_multicore_nd_shard_round_robin_input_to_grid_2d_output(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape,
        grid=shard_core_grid,
        orientation=input_shard_orientation,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape,
        grid=shard_core_grid,
        orientation=input_shard_orientation,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.GRID_2D,
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[2, 96, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([3, 64, 128]),
        ttnn.Shape([64, 128]),
        ttnn.Shape([2, 64, 128]),
        ttnn.Shape([1, 64, 128]),
    ],
)
@pytest.mark.parametrize(
    "output_shard_shape",
    [
        ttnn.Shape([32, 128]),
        ttnn.Shape([96, 128]),
        ttnn.Shape([1, 96, 128]),
        ttnn.Shape([2, 96, 128]),
        ttnn.Shape([64, 128]),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
    ],
)
def test_untilize_multicore_nd_shard_to_nd_shard_spec_different_shard_specs_shard_shape_flattened(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "input_shard_shape",
    [
        ttnn.Shape([3, 96, 96]),
    ],
)
@pytest.mark.parametrize(
    "output_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        )
    ],
)
def test_untilize_multicore_nd_shard_to_legacy_shard(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_memory_layout,
    output_shard_orientation,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    torch.manual_seed(0)
    shard_core_grid = standard_shard_core_grid
    if output_memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        shard_core_grid = block_shard_core_grid
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)
    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    # Shard Memory Layout Map
    shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Output memory config
    output_shard_memory_layout = shard_memory_layout_map[output_memory_layout]
    output_shard_spec = ttnn.ShardSpec(
        output_shard_memory_layout["shard_grid"], output_shard_memory_layout["shard_shape"], output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize("input_shard_shape", [ttnn.Shape([3, 96, 96])])
@pytest.mark.parametrize(
    "output_memory_layout, output_shard_shape, output_shard_core_grid",
    [
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (192, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
        ),
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (512, 96),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (192, 96),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ),
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
def test_untilize_multicore_nd_shard_to_legacy_shard_uneven_output(
    device,
    dtype,
    tensor_shape,
    input_shard_shape,
    output_memory_layout,
    output_shard_shape,
    output_shard_core_grid,
    output_shard_orientation,
    input_shard_orientation,
):
    torch.manual_seed(0)

    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape,
        grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        orientation=input_shard_orientation,
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    output_shard_spec = ttnn.ShardSpec(output_shard_core_grid, output_shard_shape, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("tensor_shape", [[4, 128, 128]])
@pytest.mark.parametrize(
    "output_nd_shard_shape",
    [
        ttnn.Shape([2, 64, 64]),
    ],
)
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize(
    "output_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            4,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        )
    ],
)
def test_untilize_multicore_legacy_shard_to_nd_shard(
    device,
    dtype,
    tensor_shape,
    output_nd_shard_shape,
    input_memory_layout,
    output_shard_orientation,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    torch.manual_seed(0)
    shard_core_grid = standard_shard_core_grid
    if input_memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        shard_core_grid = block_shard_core_grid

    num_tensor_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_tensor_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[num_tensor_dims - 1]

    # Shard shapes for input legacy sharding
    height_sharded_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_sharded_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_sharded_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )

    input_shard_memory_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_sharded_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {
            "shard_grid": block_shard_core_grid,
            "shard_shape": block_sharded_shard_shape,
        },
    }

    # Input memory config (legacy sharding)
    input_shard_memory_layout = input_shard_memory_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(
        input_shard_memory_layout["shard_grid"], input_shard_memory_layout["shard_shape"], input_shard_orientation
    )
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(
        input_torch_tensor,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        memory_config=input_memory_config,
    )

    # Output ND shard spec
    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_nd_shard_shape, grid=shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config, use_multicore=True)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


def untilize_nd_shard_spec_to_same_shard_spec_test_helper(
    device, shape, dtype, core_start, core_end, shard_across_dims
):
    """
    Test untilize with ND shard spec.
    """
    torch.manual_seed(0)
    core_ranges = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(core_start), ttnn.CoreCoord(core_end))})

    nd_spec = ttnn.TensorSpec(
        shape=shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
    ).sharded_across_dims(shard_across_dims, core_ranges)

    torch_tensor = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_tensor = ttnn.from_torch(torch_tensor, spec=nd_spec, device=device)

    untilized_tensor = ttnn.untilize(ttnn_tensor)
    assert_equal(torch_tensor, ttnn.to_torch(untilized_tensor))


@pytest.mark.parametrize("shape", [[4, 512, 768]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    ("core_start", "core_end"),
    [((0, 0), (1, 3)), ((0, 0), (1, 2)), ((0, 0), (3, 3)), ((0, 0), (4, 4)), ((1, 1), (2, 3))],
)
@pytest.mark.parametrize("shard_across_dims", [[0, 1], [0, 1, 2], [1, 2]])
def test_untilize_nd_shard_spec_to_same_shard_spec3D(device, shape, dtype, core_start, core_end, shard_across_dims):
    untilize_nd_shard_spec_to_same_shard_spec_test_helper(device, shape, dtype, core_start, core_end, shard_across_dims)


@pytest.mark.parametrize("shape", [[64, 3, 256, 256]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    ("core_start", "core_end"),
    [
        ((0, 0), (7, 7)),
        ((0, 0), (7, 6)),
    ],
)
@pytest.mark.parametrize("shard_across_dims", [[0, 1], [0, 1, 2], [0, 1, 2, 3]])
def test_untilize_nd_shard_spec_to_same_shard_spec4D(device, shape, dtype, core_start, core_end, shard_across_dims):
    untilize_nd_shard_spec_to_same_shard_spec_test_helper(device, shape, dtype, core_start, core_end, shard_across_dims)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape",
    [
        ([3, 128, 160], ttnn.Shape([2, 64, 64])),
        ([3, 160, 160], ttnn.Shape([2, 64, 64])),
        ([3, 192, 160], ttnn.Shape([2, 64, 64])),
        ([3, 192, 128], ttnn.Shape([2, 64, 64])),
        ([4, 128, 160], ttnn.Shape([3, 96, 96])),
        ([2, 4, 128, 160], ttnn.Shape([2, 3, 96, 96])),
    ],
)
@pytest.mark.parametrize(
    "input_shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "shard_core_grid",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))}),
    ],
)
def test_untilize_nd_shard_to_same_shard_spec_uneven_input_shard_spec(
    device,
    dtype,
    tensor_shape,
    shard_shape,
    input_shard_orientation,
    shard_core_grid,
):
    torch.manual_seed(0)
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
    ).sharded(shard_shape, shard_core_grid, orientation=input_shard_orientation)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

    ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor)

    assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape, shard_core_grid",
    [
        # Even: two shards per core. The shard spans 2 batches, so it has no 2D shard-spec equivalent.
        (
            [4, 128, 256],
            ttnn.Shape([2, 64, 128]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
        # Uneven: several shards per core, unequal across cores, partial edge shards.
        (
            [3, 192, 160],
            ttnn.Shape([2, 64, 64]),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 2))}),
        ),
    ],
)
def test_untilize_nd_shard_to_same_shard_spec_32bit_dest(device, dtype, tensor_shape, shard_shape, shard_core_grid):
    # 32-bit input dtypes turn on fp32_dest_acc_en, which unpacks the input straight to Dest.
    # The second run is a program-cache hit on new allocations: both borrowed DFBs must rebind to them.
    torch.manual_seed(0)
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
    ).sharded(shard_shape, shard_core_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    keep_alive = []  # keeps the first run's tensors allocated so the second run gets new addresses
    entries = None
    for i in range(2):
        if dtype == ttnn.float32:
            input_torch_tensor = torch.randn(tensor_shape, dtype=torch.float32)
        else:
            input_torch_tensor = torch.randint(0, 1 << 20, tensor_shape, dtype=torch.int32)
        input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=tensor_spec, device=device)

        ttnn_output_tensor = ttnn.untilize(input_ttnn_tensor)

        assert ttnn_output_tensor.memory_config() == input_ttnn_tensor.memory_config()
        assert_equal(input_torch_tensor, ttnn.to_torch(ttnn_output_tensor).to(input_torch_tensor.dtype))

        if i == 0:
            entries = device.num_program_cache_entries()
            assert entries >= 1, "the first invocation should have populated the program cache"
        else:
            assert device.num_program_cache_entries() == entries, "untilize must reuse the cached program"
            assert input_ttnn_tensor.buffer_address() != keep_alive[0].buffer_address()
            assert ttnn_output_tensor.buffer_address() != keep_alive[1].buffer_address()
        keep_alive += [input_ttnn_tensor, ttnn_output_tensor]

    device.disable_and_clear_program_cache()


# --- Codegen-path coverage ---
#
# ttnn.untilize routes gate-supported cases to codegen and the rest to native, and offers no way to
# ask for one: the verification-only entries below live in the private module for that reason (see
# untilize_force.hpp). The nightly routing suite only asserts the *rejected* cases fall back to
# native, so nothing there fails if a codegen kernel itself breaks -- these pin codegen and compare
# it against native on the same input. That comparison is exact for every dtype below because
# untilize only relayouts values, so any mismatch is a real kernel bug rather than tolerance.
#
# One case per writer the program factory can pick (untilize_codegen_supported.cpp decides which
# shapes are in scope at all):
#   multi-tile-row, tile-aligned -> row-parallel writer, one tile row per core
#   single tile-row, Wt > 1      -> column-parallel writer, tile columns split across the grid
#   non-tile-aligned bfloat16    -> row-parallel writer's unpadding path, which skips pad rows
# bfloat8_b appears only tile-aligned: the gate routes non-aligned bfloat8_b to native because
# the reference casts it to bfloat16 first, a step this implementation does not have.
codegen_supported_cases = [
    # (tensor_shape, dtype, output_buffer_type)
    ([2, 2, 64, 128], ttnn.bfloat16, ttnn.BufferType.DRAM),
    ([2, 2, 64, 128], ttnn.bfloat8_b, ttnn.BufferType.DRAM),
    ([2, 2, 64, 128], ttnn.bfloat16, ttnn.BufferType.L1),
    ([32, 512], ttnn.bfloat16, ttnn.BufferType.DRAM),
    ([1, 2, 100, 68], ttnn.bfloat16, ttnn.BufferType.DRAM),
]

codegen_case_ids = [
    "row_parallel|bfloat16|dram",
    "row_parallel|bfloat8_b|dram",
    "row_parallel|bfloat16|l1",
    "column_parallel|bfloat16|dram",
    "unpadding|bfloat16|dram",
]


_force_native = ttnn._ttnn.operations.data_movement.untilize_force_native
_force_codegen = ttnn._ttnn.operations.data_movement.untilize_force_codegen


def _codegen_input_tensor(device, tensor_shape, dtype):
    return ttnn.from_torch(
        torch.randn(tensor_shape, dtype=torch.bfloat16), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )


@pytest.mark.parametrize("tensor_shape, dtype, output_buffer_type", codegen_supported_cases, ids=codegen_case_ids)
def test_untilize_codegen(device, tensor_shape, dtype, output_buffer_type):
    torch.manual_seed(42)
    input_ttnn_tensor = _codegen_input_tensor(device, tensor_shape, dtype)
    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, output_buffer_type)

    golden = _force_native(input_ttnn_tensor, memory_config=output_memory_config)
    output = _force_codegen(input_ttnn_tensor, memory_config=output_memory_config)

    assert output.shape == golden.shape, f"Output shape {output.shape} does not match native shape {golden.shape}"
    assert_equal(ttnn.to_torch(golden), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "tensor_shape",
    [[2, 2, 64, 128], [32, 512]],
    ids=["row_parallel", "column_parallel"],
)
def test_pc_untilize_codegen(device, tensor_shape):
    torch.manual_seed(42)
    num_iters = 3
    input_tensors = [_codegen_input_tensor(device, tensor_shape, ttnn.bfloat16) for _ in range(num_iters)]
    goldens = [ttnn.to_torch(_force_native(tensor)) for tensor in input_tensors]

    for i in range(num_iters):
        with device.cache_entries_counter.measure():
            output = _force_codegen(input_tensors[i])

        assert_equal(goldens[i], ttnn.to_torch(output))
        if i == 0:
            base_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"


# The sub_core_grids factory shares its writer kernel
# (writer_unary_stick_layout_split_rows_interleaved_parallel_columns) with the
# parallelize-column factory. That kernel consumes (num_sticks / TILE_HEIGHT) *
# num_tiles_per_core tiles via wait_front, but reader/compute only push
# num_tiles_per_core tiles per core. ntiles_per_column > 1 violates this
# producer/consumer contract, so validate_on_program_cache_miss must reject it.
@pytest.mark.parametrize(
    "input_shape, num_cores",
    [
        ([1, 1, 64, 1024], 8),  # ntiles_per_column=2
        ([1, 1, 96, 512], 8),  # ntiles_per_column=3
    ],
)
def test_untilize_sub_core_grids_multi_tile_height_rejected(device, input_shape, num_cores, expect_error):
    """Tall tensors (ntiles_per_column > 1) with sub_core_grids must be rejected, not hung."""
    torch.manual_seed(0)
    input_torch = torch.randn(input_shape, dtype=torch.bfloat16)
    input_ttnn = ttnn.from_torch(
        input_torch,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    sub_core_grids = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    with expect_error(RuntimeError, "sub_core_grid untilize only supports"):
        ttnn.untilize(input_ttnn, use_multicore=True, sub_core_grids=sub_core_grids)


def test_untilize_sub_core_grids_single_tile_height(device):
    """Single-tile-height tensor (ntiles_per_column == 1) with sub_core_grids still works."""
    torch.manual_seed(0)
    input_shape = [1, 1, 32, 1024]  # height=32 = one tile row → ntiles_per_column=1
    num_cores = 8
    input_torch = torch.randn(input_shape, dtype=torch.bfloat16)
    input_ttnn = ttnn.from_torch(
        input_torch,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    sub_core_grids = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    output = ttnn.untilize(input_ttnn, use_multicore=True, sub_core_grids=sub_core_grids)
    assert_equal(input_torch, ttnn.to_torch(output))


@pytest.mark.parametrize("warmup", [False, True], ids=["cold", "warmup_then_constrain"])
@pytest.mark.parametrize("headroom_regime", ["shallower_cb_plan", "no_cb_plan_fits"])
def test_untilize_codegen_with_resident_l1_buffers(device, headroom_regime, warmup):
    """Regression: the codegen CB plan must be budgeted against LIVE L1 occupancy.

    Statically allocated CBs grow upward from the allocator's base L1 address while L1 tensors are
    allocated downward from the top of L1, so the space actually available to a program's CBs is
    lowest_occupied_compute_l1_address() - base, not the whole of L1. The codegen path originally
    planned against the whole of L1, which is only correct on an otherwise-idle device; with a
    model's weights/trace buffers resident in L1 it planned a CB region that overlapped them and
    ProgramImpl::validate_circular_buffer_region() aborted the run with

        Statically allocated circular buffers in program N clash with L1 buffers on core range ...

    rather than degrading to a shallower CB plan (or falling back to native). Seen end-to-end on
    Gemma-3-4B in trace mode; reproduced here at the op level by pinning a persistent interleaved
    L1 tensor before untilizing.

    Two regimes, both of which must simply produce the right answer:
      - shallower_cb_plan: enough headroom for the single-buffered codegen plan but not the
        double-buffered one, so the program factory must degrade the tier it picks.
      - no_cb_plan_fits: not even the single-buffered codegen plan fits, so ttnn.untilize's routing
        (codegen_cb_plan_fits_live_l1) must send the call to the native untilize op instead of
        dispatching a codegen program that has no CB plan.

    This asserts only on the result, never on which implementation served it.

    warmup=True first untilizes with free L1 (caches a roomier plan), deallocates that
    output, then constrains L1. The CB-tier / Native-block-split is in the program-cache
    key, so the second call must miss and rebuild rather than clash.
    """
    torch.manual_seed(42)

    TILE_BYTES = 2048  # bfloat16 tile
    info = ttnn._ttnn.reports.get_device_info(device)

    # Wt wide enough that the whole-of-L1 budget selects a double-buffered CB plan, but still
    # inside the gate's wide-chunk threshold (2 * Wt * 2048 <= 800_000 => Wt <= 195). Two tile
    # rows keep this on the row-parallel writer, whose CB plan is sized by Wt.
    wt = 192
    height_tiles = 2
    single_buffer_bytes = 2 * wt * TILE_BYTES  # cb_in + cb_out, one slot each
    double_in_bytes = 3 * wt * TILE_BYTES  # 2x cb_in + 1x cb_out

    # cb_limit is exactly the whole-of-L1 budget the buggy plan used: worker L1 minus the base.
    if info.cb_limit < double_in_bytes:
        pytest.skip(f"needs at least {double_in_bytes} B of CB space, device offers {info.cb_limit} B")

    if headroom_regime == "shallower_cb_plan":
        # A headroom window that fits the single-buffer plan but NOT the double-buffered one, so
        # the only non-clashing codegen plan is unambiguous and an unbudgeted build provably
        # overruns it.
        headroom_target = single_buffer_bytes + 64 * 1024
        expected_headroom = (single_buffer_bytes, double_in_bytes)
    else:
        # Below every codegen tier, so the factory has to hand off to native. Still generous
        # enough for native's own blocked CBs, which it sizes against the same live L1 space.
        headroom_target = 256 * 1024
        if headroom_target >= single_buffer_bytes:
            pytest.skip("device L1 headroom cannot be driven below the smallest codegen CB plan")
        expected_headroom = (0, single_buffer_bytes)

    tiles_per_bank = (info.cb_limit - headroom_target) // TILE_BYTES
    if tiles_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")

    # Built before the L1 reservation so that any device-side tilize in from_torch runs with the
    # usual amount of L1 available; only the untilize under test should see the pressure.
    # untilize only relayouts values, so the input is its own golden.
    input_torch_tensor = torch.randn([1, 1, 32 * height_tiles, 32 * wt], dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    if warmup:
        warmup_output = ttnn.untilize(input_ttnn_tensor)
        assert_equal(input_torch_tensor, ttnn.to_torch(warmup_output))
        ttnn.deallocate(warmup_output)

    # Interleaved L1 spreads pages round-robin over every bank, so tiles_per_bank tiles per bank
    # pushes the lowest occupied L1 address down on all of them. Allocated directly on device: the
    # contents are irrelevant, only the occupancy matters.
    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        # Guard against a vacuous pass: if the reservation did not land where intended there is no
        # L1 pressure left to regress against.
        actual_headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        low, high = expected_headroom
        assert low <= actual_headroom < high, (
            f"resident L1 buffer left {actual_headroom} B above the CB base; the {headroom_regime} "
            f"regime needs it in [{low}, {high})"
        )

        output = ttnn.untilize(input_ttnn_tensor)

        assert_equal(input_torch_tensor, ttnn.to_torch(output))
    finally:
        ttnn.deallocate(resident)


@pytest.mark.parametrize(
    "dtype, tile_aligned, output_in_l1",
    [(ttnn.bfloat8_b, True, False), (ttnn.bfloat8_b, True, True), (ttnn.bfloat16, False, False)],
    ids=["bfloat8_b_tile_aligned", "bfloat8_b_tile_aligned_l1_output", "bfloat16_unpadding"],
)
def test_untilize_codegen_native_tier_routes_to_native(device, expect_error, dtype, tile_aligned, output_in_l1):
    """The codegen op's Native tier (no codegen CB plan fits live L1) is served by the native
    untilize op through ttnn.untilize's routing, not by the codegen op reaching into another
    device-op's program factories.

    All cases are in the codegen gate's static scope (supported_by_codegen is true), and all pin
    a resident L1 buffer so that not even the single-buffered codegen CB plan fits the L1 that is
    free right now. The routed call must then produce the right answer via native, and the forced
    codegen entry (which by design never falls back) must fail loudly on the same L1 state.

      - bfloat8_b_tile_aligned: the codegen plan is sized by two bf16 OUTPUT tiles per Wt
        (planning tile = max(in, out) = 2048 B) while the native op's row-fits-in-L1 check
        (enough_space_height) sizes one bf8_b INPUT tile plus one bf16 OUTPUT tile per Wt
        (1088 + 2048 B). A headroom window between the two makes codegen land on Native while
        native selects its ordinary multicore factory. Before the Native tier was lifted into
        ttnn.untilize, this configuration threw ("native fallback selected a program factory
        without descriptor support") because that factory is Metal 2.0 and no longer exposes
        create_descriptor.
      - bfloat8_b_tile_aligned_l1_output: same window, with the (bf16) output interleaved in L1,
        so both the codegen gate and native's check must reserve the pending output by its
        OUTPUT dtype; sizing that reservation by the bf8_b input under-reserves it by half.
      - bfloat16_unpadding: the non-tile-aligned (with-unpadding) codegen path, routed to the
        native untilize_with_unpadding op.

    Every tile row is given to a different core (total tile rows == compute grid area) so the
    codegen planner sizes its CBs by the whole tile row (Wt), like the two native checks do.
    """
    torch.manual_seed(42)

    BF16_TILE_BYTES = 2048
    BF8_TILE_BYTES = 1088
    info = ttnn._ttnn.reports.get_device_info(device)
    grid = device.compute_with_storage_grid_size()
    total_tile_rows = grid.x * grid.y

    if tile_aligned:
        wt = 128
        # Native's enough_space_height threshold (one input tile + one output tile per Wt) ..
        # codegen's single-buffer plan (two planning tiles = max(in, out) = bf16 out tile per Wt).
        low_bound = wt * (BF8_TILE_BYTES + BF16_TILE_BYTES)
        single_buffer_bytes = 2 * wt * BF16_TILE_BYTES
        headroom_target = (low_bound + single_buffer_bytes) // 2
        expected_headroom = (low_bound, single_buffer_bytes)
        input_torch_tensor = torch.randn([1, total_tile_rows, 32, 32 * wt], dtype=torch.bfloat16)
    else:
        wt = 192  # inside the gate's wide-chunk threshold: 2 * 192 * 2048 <= 800_000
        single_buffer_bytes = 2 * wt * BF16_TILE_BYTES
        headroom_target = 512 * 1024
        expected_headroom = (0, single_buffer_bytes)
        # Non-tile-aligned logical width (padded width stays 32 * wt).
        input_torch_tensor = torch.randn([1, total_tile_rows, 32, 32 * wt - 1], dtype=torch.bfloat16)

    output_memory_config = ttnn.L1_MEMORY_CONFIG if output_in_l1 else ttnn.DRAM_MEMORY_CONFIG
    if output_in_l1:
        # Both the codegen gate and native's check reserve the output's per-core footprint out of
        # the free L1 before deciding, so shift the window up by exactly that reservation: the
        # busiest bank's share of the row-major (bf16) output pages.
        out_row_bytes = 32 * wt * 2  # one row-major page: a bf16 row of the padded width
        out_pages = total_tile_rows * 32
        pending_out_bytes = -(-out_pages // info.l1_num_banks) * out_row_bytes
        headroom_target += pending_out_bytes
        expected_headroom = (expected_headroom[0] + pending_out_bytes, expected_headroom[1] + pending_out_bytes)

    if info.cb_limit <= headroom_target:
        pytest.skip(f"needs more than {headroom_target} B of CB space, device offers {info.cb_limit} B")
    tiles_per_bank = (info.cb_limit - headroom_target) // BF16_TILE_BYTES
    if tiles_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")

    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    # bfloat8_b rounds the values; the golden is what native produces for the same input, which
    # is exact against codegen/native alike since untilize only relayouts values.
    golden = ttnn.to_torch(_force_native(input_ttnn_tensor))

    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        actual_headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        low, high = expected_headroom
        assert (
            low <= actual_headroom < high
        ), f"resident L1 buffer left {actual_headroom} B above the CB base; this case needs it in [{low}, {high})"

        # The forced codegen entry skips the live-L1 gate on purpose; with no codegen CB plan fitting
        # it must fail in the codegen program factory rather than quietly serve native.
        with expect_error(RuntimeError, "no codegen CB plan fits"):
            _force_codegen(input_ttnn_tensor, memory_config=output_memory_config)

        output = ttnn.untilize(input_ttnn_tensor, memory_config=output_memory_config)
        assert output.layout == ttnn.ROW_MAJOR_LAYOUT
        assert_equal(golden, ttnn.to_torch(output))
    finally:
        ttnn.deallocate(resident)


@pytest.mark.parametrize("side", ["plan_fits_by_zero_slack", "plan_misses_by_one_granule"])
def test_untilize_codegen_gate_agrees_with_factory_at_cb_plan_boundary(device, expect_error, side):
    """ttnn.untilize's live-L1 gate (codegen_cb_plan_fits_live_l1) and the codegen program factory
    must agree at the tightest boundary the allocator can produce.

    The gate predicts the L1 the factory will see by subtracting the pending output's per-core
    reservation (get_pending_l1_output_reservation) from the L1 free before the output is
    allocated; the factory then plans against the L1 free after that allocation. Were the
    reservation smaller than what the allocator actually takes -- e.g. pages rounded to the L1
    alignment while the L1 free lists round every allocation up to the DRAM alignment -- a case
    inside that gap would pass the gate and then fail in the factory with "no codegen CB plan
    fits" instead of being routed to native. The reservation mirrors the allocator's rounding, so
    the gate is never more permissive than the factory; this pins that at zero slack.

    A ROW_MAJOR resident with 64 B pages (one allocation granule on every architecture) sets the
    L1 free so that, after the bf16 output's own footprint, the codegen budget is exactly the
    single-buffered plan (plan_fits_by_zero_slack) or one granule short of it
    (plan_misses_by_one_granule). The forced codegen entry skips the gate, so it shows what the
    factory does on its own: it must build in the first case and fail loudly in the second, and
    the routed call must be correct in both.
    """
    torch.manual_seed(42)

    BF16_TILE_BYTES = 2048
    GRANULE = 64  # a multiple of the L1 free lists' allocation alignment (32 B on WH, 64 B on BH)
    info = ttnn._ttnn.reports.get_device_info(device)
    grid = device.compute_with_storage_grid_size()
    total_tile_rows = grid.x * grid.y

    # One tile row per core, so the codegen planner sizes its CBs by the whole row (Wt).
    wt = 128
    single_buffer_bytes = 2 * wt * BF16_TILE_BYTES
    # The output's per-core footprint: the busiest bank's share of its row-major bf16 pages, each a
    # multiple of 64 B, so it is exactly what the allocator takes for it.
    out_row_bytes = 32 * wt * 2
    out_pages = total_tile_rows * 32
    pending_out_bytes = -(-out_pages // info.l1_num_banks) * out_row_bytes

    # Resident pages are 64 B, so the achievable headroom is quantized at GRANULE; flooring the
    # page count leaves the codegen budget in [target, target + GRANULE).
    budget_target = single_buffer_bytes if side == "plan_fits_by_zero_slack" else single_buffer_bytes - GRANULE
    headroom_target = pending_out_bytes + budget_target
    if info.cb_limit <= headroom_target:
        pytest.skip(f"needs more than {headroom_target} B of CB space, device offers {info.cb_limit} B")
    resident_pages_per_bank = (info.cb_limit - headroom_target) // GRANULE
    if resident_pages_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")

    input_torch_tensor = torch.randn([1, total_tile_rows, 32, 32 * wt], dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # bf16 ROW_MAJOR rows of 32 elements are 64 B pages; resident_pages_per_bank * l1_num_banks of
    # them put exactly resident_pages_per_bank pages on every bank.
    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([resident_pages_per_bank * info.l1_num_banks, 32]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        actual_headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        codegen_budget = actual_headroom - pending_out_bytes
        assert budget_target <= codegen_budget < budget_target + GRANULE, (
            f"resident L1 buffer left a codegen budget of {codegen_budget} B; this case needs it in "
            f"[{budget_target}, {budget_target + GRANULE})"
        )

        if side == "plan_fits_by_zero_slack":
            forced = _force_codegen(input_ttnn_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)
            assert_equal(input_torch_tensor, ttnn.to_torch(forced))
            ttnn.deallocate(forced)
        else:
            with expect_error(RuntimeError, "no codegen CB plan fits"):
                _force_codegen(input_ttnn_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)

        output = ttnn.untilize(input_ttnn_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)
        assert output.layout == ttnn.ROW_MAJOR_LAYOUT
        assert_equal(input_torch_tensor, ttnn.to_torch(output))
    finally:
        ttnn.deallocate(resident)


def test_untilize_with_unpadding_bfloat8_b_l1_output_sizes_row_check_by_output_dtype(device):
    """ttnn::untilize_with_unpadding's row-fits-in-L1 check (enough_space_height) must size the
    output CB estimate and the pending L1 output reservation by the OUTPUT dtype, which is bf16 for
    a bf8_b input -- the same accounting ttnn::untilize applies, now shared through
    untilize_output_dtype so the two composites cannot drift.

    Sized by the input dtype instead, the check under-estimated the row factory's output CB (1088 B
    rather than 2048 B per tile) and reserved nothing for the output: a bf8_b ROW_MAJOR TensorSpec
    cannot be constructed ("Only TILE layout is supported for BFLOAT8_B dtype"), which the
    reservation helper treats as nothing to reserve. A headroom window between the two thresholds
    therefore made the check select the row factory (UntilizeWithUnpaddingMultiCoreInterleaved),
    whose input+output CBs then clashed with the freshly allocated L1 output ("Statically allocated
    circular buffers ... clash with L1 buffers"); sized correctly, the same window selects the
    block factory.

    bf8_b with a non-tile-aligned logical shape is outside the codegen gate's static scope, so this
    is the plain native route (ttnn.untilize -> untilize_native -> untilize_with_unpadding). A
    single tile row of 32 tiles keeps the pending output small next to the per-tile
    under-estimate and stays under the wide-row heuristic (num_tiles_per_row > 32) that would
    otherwise pick the block factory regardless of the check.
    """
    torch.manual_seed(42)

    BF16_TILE_BYTES = 2048
    BF8_TILE_BYTES = 1088
    BF16_BYTES = 2
    L1_PAGE_ALIGNMENT = 16
    GRANULE = 64
    info = ttnn._ttnn.reports.get_device_info(device)

    wt = 32
    logical_width = 32 * wt - 1  # non-tile-aligned, so the native route goes through untilize_with_unpadding
    out_pages = 32  # one tile row of row-major output rows
    pages_on_fullest_bank = -(-out_pages // info.l1_num_banks)

    def pending_bytes(row_bytes):
        aligned_row = -(-row_bytes // L1_PAGE_ALIGNMENT) * L1_PAGE_ALIGNMENT
        return -(-(pages_on_fullest_bank * aligned_row) // GRANULE) * GRANULE

    # The row factory's CBs are one input tile plus one output tile per Wt; the check selects it
    # when the L1 free after the pending output exceeds them.
    correct_threshold = pending_bytes(logical_width * BF16_BYTES) + wt * (BF8_TILE_BYTES + BF16_TILE_BYTES)
    # Input-dtype-sized: no reservation (unconstructible bf8_b ROW_MAJOR spec) and two 1088 B tiles per Wt.
    input_dtype_sized_threshold = wt * (BF8_TILE_BYTES + BF8_TILE_BYTES)
    assert input_dtype_sized_threshold < correct_threshold, "this shape does not separate the two checks"

    headroom_target = (input_dtype_sized_threshold + correct_threshold) // 2
    expected_headroom = (input_dtype_sized_threshold, correct_threshold)
    if info.cb_limit <= headroom_target:
        pytest.skip(f"needs more than {headroom_target} B of CB space, device offers {info.cb_limit} B")
    tiles_per_bank = (info.cb_limit - headroom_target) // BF16_TILE_BYTES
    if tiles_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")

    input_torch_tensor = torch.randn([1, 1, 32, logical_width], dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(
        input_torch_tensor, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
    )
    # bfloat8_b rounds the values; untilize only relayouts them, so the host read-back is the golden.
    golden = ttnn.to_torch(input_ttnn_tensor)

    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        actual_headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        low, high = expected_headroom
        assert (
            low <= actual_headroom < high
        ), f"resident L1 buffer left {actual_headroom} B above the CB base; this case needs it in [{low}, {high})"

        output = ttnn.untilize(input_ttnn_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)
        assert output.layout == ttnn.ROW_MAJOR_LAYOUT
        assert list(output.shape) == [1, 1, 32, logical_width]
        assert_equal(golden, ttnn.to_torch(output))
    finally:
        ttnn.deallocate(resident)


@pytest.mark.parametrize(
    "tensor_shape",
    [
        (1, 1, 32, 7328),
        (1, 1, 128, 7328),
        (1, 1, 64, 8192),
        (1, 1, 96, 7392),
        (1, 1, 160, 6304),
        (2, 1, 64, 7328),
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
def test_untilize_block_per_node_cb_size(device, tensor_shape, dtype):
    torch.manual_seed(42)
    dram_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    keep_alive = []
    entries = None
    for i in range(2):
        torch_input = torch.randn(tensor_shape, dtype=torch.bfloat16)
        tt_tiled = ttnn.from_torch(
            torch_input,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dram_cfg,
            device=device,
        )

        tt_rm = ttnn.untilize(tt_tiled, use_multicore=True)
        keep_alive += [tt_tiled, tt_rm]

        assert tt_rm.layout == ttnn.ROW_MAJOR_LAYOUT
        assert_equal(torch_input, ttnn.to_torch(tt_rm))

        if i == 0:
            entries = device.num_program_cache_entries()
            assert entries >= 1, "the first invocation should have populated the program cache"
        else:
            assert (
                device.num_program_cache_entries() == entries
            ), "untilize must reuse the cached program on a cache hit"

    device.disable_and_clear_program_cache()


# UINT8 regression: untilize compute copies tiles through Dest; 16-bit Dest zeroed UINT8.
@pytest.mark.parametrize("tensor_shape", [[1, 1, 64, 64], [2, 2, 128, 128]])
def test_untilize_dtype_uint8(device, tensor_shape):
    torch.manual_seed(0)
    x = torch.randint(0, 256, tensor_shape, dtype=torch.uint8)
    t = ttnn.from_torch(x, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.untilize(t))
    assert torch.equal(got, x)


# INT8 regression: untilize moves the bytes as UInt8; the Int8 format turned -128 into 0.
@pytest.mark.parametrize("tensor_shape", [[1, 1, 64, 64], [1, 2, 45, 70]], ids=["aligned", "padded"])
def test_untilize_dtype_int8_min_value(device, tensor_shape):
    x = torch.randint(-128, 128, tensor_shape, generator=torch.Generator().manual_seed(0), dtype=torch.int8)
    x.view(-1)[::3] = -128
    t = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)), x)


def _h3_untilize_rows():
    # Full packed sequence lengths of the MiniMax-H3 DiT on 4x8 (8 chips x 74..470 tile rows), 148 as the warm point.
    return [rows * 32 * 8 for rows in (148, 74, 287, 427, 470)]


# These drive the native multi-core prim directly (what ttnn.embedding calls for a TILE table); the
# routed ttnn.untilize may take the codegen prim, which hashes the full shape. `runtime_rows` opts in.
@pytest.mark.parametrize("width", [96, 32])
def test_untilize_multi_core_dynamic_rows_flat_cache(device, width):
    """The H3 output select untilizes [pad_to, 96] / [pad_to, 32] tables: one program over every served length."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(rows):
        torch_input = torch.randn((rows, width), dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        tt_output = _force_native(
            tt_input, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True, runtime_rows=True
        )
        assert tt_output.layout == ttnn.ROW_MAJOR_LAYOUT
        assert_equal(torch_input, ttnn.to_torch(tt_output))

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    # ... down to one tile row, where every core but the first returns before its compute start-up.
    assert_program_cache_flat(device, run, _h3_untilize_rows() + [32])
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("width", [96, 32])
def test_untilize_multi_core_default_rows_miss_bit_exact(device, width):
    """Without the flag the row count stays in the hash (main's program and split): every new height
    misses, down to a one-tile-row input, and the output is bit-exact."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(rows):
        torch_input = torch.randn((rows, width), dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        tt_output = _force_native(tt_input, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True)
        assert tt_output.layout == ttnn.ROW_MAJOR_LAYOUT
        assert_equal(torch_input, ttnn.to_torch(tt_output))

    rows = _h3_untilize_rows()[:3] + [32]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, rows, miss_indices=tuple(range(1, len(rows))))
    assert device.num_program_cache_entries() == len(rows)


def test_untilize_multi_core_width_or_dtype_change_misses(device):
    """Only the row count is runtime: a new width, dtype or memory config needs its own program."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(variant):
        rows, width, dtype, out_mem = variant
        torch_input = torch.randn((2, rows, width), dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        tt_output = _force_native(tt_input, memory_config=out_mem, use_multicore=True, runtime_rows=True)
        assert_quality(ttnn.to_torch(tt_input), ttnn.to_torch(tt_output), dtype)

    variants = [
        (256, 128, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
        (32, 128, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
        (4096, 128, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
        (256, 256, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),  # width: new program
        (256, 128, ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG),  # dtype: new program
        (256, 128, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),  # output memory config: new program
    ]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, variants, miss_indices=(3, 4, 5))


# ND-sharded DRAM input: the kernels run on the DRAM-bank worker cores, which are not the cores of the shard grid.
# The per-core block count must follow the shards each worker processes, otherwise the device never finishes.
@pytest.mark.parametrize("tensor_shape", [[1, 1, 64, 64], [2, 1, 96, 128]])
@pytest.mark.parametrize("output_kind", ["interleaved_dram", "nd_dram", "interleaved_l1"])
@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["round_robin_1d", "contiguous_1d"],
)
def test_untilize_multicore_nd_shard_dram_input(device, tensor_shape, output_kind, distribution_strategy):
    torch.manual_seed(0)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    shard_shape = ttnn.Shape([1, 1, 32, 32])
    nd_shard_spec = ttnn.NdShardSpec(shard_shape, grid, ttnn.ShardOrientation.ROW_MAJOR, distribution_strategy)
    nd_dram_config = ttnn.MemoryConfig(ttnn.BufferType.DRAM, nd_shard_spec)

    torch_input = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=nd_dram_config
    )
    output_memory_config = {
        "interleaved_dram": ttnn.DRAM_MEMORY_CONFIG,
        "nd_dram": nd_dram_config,
        "interleaved_l1": ttnn.L1_MEMORY_CONFIG,
    }[output_kind]

    output_tensor = ttnn.untilize(input_tensor, memory_config=output_memory_config)
    assert_equal(torch_input, ttnn.to_torch(output_tensor))


# Row-major binary op on an ND-sharded DRAM operand converts to TILE and back with ttnn.untilize, so it reaches the
# ND-sharded DRAM input path above.
def test_subtract_scalar_row_major_nd_sharded_dram(device):
    torch.manual_seed(0)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        ttnn.Shape([1, 1, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    )
    nd_dram_config = ttnn.MemoryConfig(ttnn.BufferType.DRAM, nd_shard_spec)
    # multiples of 1/8 are exact in bfloat16
    torch_input = (torch.randint(-16, 17, (1, 1, 64, 64)) / 8).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=nd_dram_config
    )
    output_tensor = ttnn.subtract(input_tensor, 1.0, memory_config=nd_dram_config)
    assert_equal(torch_input - 1, ttnn.to_torch(output_tensor))


# ND-sharded L1 input whose height is not a multiple of the tile height. The output keeps the input's tile padding, so a
# 2D output shard spec covers the padded height per plane.
@pytest.mark.parametrize("height", [127, 129])
@pytest.mark.parametrize(
    "output_kind, output_shard_height",
    [
        ("interleaved", None),
        ("height", "exact"),
        ("height", 160),
        ("width", None),
        ("block", "exact"),
    ],
)
def test_untilize_multicore_nd_shard_unaligned_height_to_legacy_shard(device, height, output_kind, output_shard_height):
    torch.manual_seed(0)
    tensor_shape = [4, height, 128]
    column = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    square = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([3, 96, 96]), grid=column, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    # distinct, bfloat16-exact values that differ between neighbouring rows
    b, r, c = torch.meshgrid(torch.arange(4), torch.arange(height), torch.arange(128), indexing="ij")
    torch_input = ((b * 137 + r * 7 + c) % 251 + 1).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, spec=tensor_spec, device=device)

    padded_height = (height + 31) // 32 * 32
    if output_kind == "interleaved":
        output_memory_config = ttnn.L1_MEMORY_CONFIG
    elif output_kind == "height":
        shard_height = padded_height if output_shard_height == "exact" else output_shard_height
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(column, (shard_height, 128), ttnn.ShardOrientation.ROW_MAJOR),
        )
    elif output_kind == "width":
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(column, (4 * padded_height, 32), ttnn.ShardOrientation.ROW_MAJOR),
        )
    else:
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(square, (2 * padded_height, 64), ttnn.ShardOrientation.ROW_MAJOR),
        )

    output_tensor = ttnn.untilize(input_tensor, memory_config=output_memory_config, use_multicore=True)
    assert_equal(torch_input, ttnn.to_torch(output_tensor))


# A height-sharded input and output with the same shard spec take the factory that copies whole shards. The output keeps
# the input's tile padding, so the padding row of each plane stays out of the next plane's rows.
@pytest.mark.parametrize("height", [127, 129])
def test_untilize_identical_height_shards_unaligned_height(device, height):
    padded_height = (height + 31) // 32 * 32
    column = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(column, (padded_height, 128), ttnn.ShardOrientation.ROW_MAJOR),
    )
    # distinct, bfloat16-exact values that differ between neighbouring rows
    b, r, c = torch.meshgrid(torch.arange(4), torch.arange(height), torch.arange(128), indexing="ij")
    torch_input = ((b * 137 + r * 7 + c) % 251 + 1).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    output_tensor = ttnn.untilize(input_tensor, memory_config=memory_config, use_multicore=True)
    assert_equal(torch_input, ttnn.to_torch(output_tensor))


# The output keeps the input's tile padding, so 2D shards sized for the logical height don't fit it. The error says so.
def test_untilize_legacy_shard_for_logical_height_explains_tile_padding(device, expect_error):
    column = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([3, 96, 96]), grid=column, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    tensor_spec = ttnn.TensorSpec(
        shape=[4, 127, 128],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    input_tensor = ttnn.from_torch(torch.ones(4, 127, 128, dtype=torch.bfloat16), spec=tensor_spec, device=device)
    output_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(column, (4 * 127, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    with expect_error(RuntimeError, "untilize keeps the input's tile padding"):
        ttnn.untilize(input_tensor, memory_config=output_memory_config, use_multicore=True)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.untilize))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.untilize))
@pytest.mark.parametrize("shape", [(2, 3, 64, 96), (2, 3, 50, 70), (1, 1, 32, 2048)], ids=["aligned", "padded", "wide"])
def test_untilize_docstring_supported_inputs(shape, dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.untilize docstring lists, on a tile-aligned
    shape, a shape with tile padding and a single wide tile row.

    BFLOAT16 inputs leave out NaN, as the docstring requires, and compare zeros by value. A BFLOAT8_B input is compared
    with its own block-float values, which its BFLOAT16 output holds exactly.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input(shape, dtype, nan=dtype != ttnn.bfloat16),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    output = ttnn.untilize(input_tensor)

    assert output.layout == ttnn.ROW_MAJOR_LAYOUT
    assert output.dtype == (ttnn.bfloat16 if dtype == ttnn.bfloat8_b else dtype)
    assert output.memory_config() == memory_config
    assert list(output.shape) == list(shape)
    assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output), signed_zeros=dtype != ttnn.bfloat16)


def _untilize_compute_builds() -> set[Path]:
    """The untilize_variable_num_blocks_metal2 binaries in the JIT cache, one directory per build."""
    base = Path(os.environ.get("TT_METAL_CACHE", Path.home() / ".cache"))
    return set(base.glob("tt-metal-cache*/**/kernels/untilize_variable_num_blocks_metal2/*"))


def _cliff_tile_rows(cores: int, per_core: int) -> int:
    """A tile row count that split_blocks_for_tilize gives per_core blocks per
    full core and a cliff core with fewer."""
    for tile_rows in range((per_core - 1) * cores + 1, per_core * cores + 1):
        blocks = -(-tile_rows // cores)
        if blocks == per_core and tile_rows % blocks:
            return tile_rows
    raise AssertionError(f"no tile row count with {per_core} blocks per core and a cliff core")


def test_untilize_with_unpadding_heights_share_compute_binary(device):
    # The interleaved factory gives its full and cliff cores one compute kernel
    # with the block count as a runtime arg, so two heights with different
    # block counts per core, each with a cliff core, build one
    # untilize_variable_num_blocks_metal2 binary. The JIT cache keeps binaries
    # on disk, so the test looks for a width it hasn't built yet: the first
    # height's new binary is then in this process's build directory, and the
    # second height must add none there. The widths stop at 32 tiles, since a
    # wider input can take the block factory, which uses another kernel.
    # Nothing in the cache is removed, and the cache is shared across commits,
    # so once it holds all 24 widths the test skips.
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y

    def untilize(tile_rows: int, width: int) -> None:
        torch_input = torch.randn((1, 1, 32 * tile_rows, width), dtype=torch.bfloat16)
        x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        y = ttnn.untilize_with_unpadding(x, output_tensor_end=(0, 0, 32 * tile_rows - 1, width - 1))
        assert torch.equal(ttnn.to_torch(y), torch_input), (tile_rows, width)

    for width_tiles in range(9, 33):
        before = _untilize_compute_builds()
        untilize(_cliff_tile_rows(cores, 3), 32 * width_tiles)
        new = _untilize_compute_builds() - before
        if new:
            break
    else:
        pytest.skip("every candidate width is already in the JIT cache")
    build_dir = next(iter(new)).parent
    assert len({b for b in new if b.parent == build_dir}) == 1, new
    before = _untilize_compute_builds()
    untilize(_cliff_tile_rows(cores, 5), 32 * width_tiles)
    added = {b for b in _untilize_compute_builds() - before if b.parent == build_dir}
    assert not added, added
