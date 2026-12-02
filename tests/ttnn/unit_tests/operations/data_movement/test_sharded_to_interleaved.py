# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import assert_equal
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
    docstring_blackhole_dtype_layout_params,
    docstring_dtype_conversion_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)


def _grid(x, y):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))})


@pytest.mark.parametrize(
    "tensor_shape, layout, dtype, memory_layout, grid, shard_shape, output_mem_config",
    [
        (
            (1, 1, 8192, 256),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 8),
            (128, 256),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 1568, 1024),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 2),
            (98, 1024),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 4096, 256),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (8, 8),
            (512, 32),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        (
            (1, 1, 200, 320),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (4, 4),
            (64, 96),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 1000, 48),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 8),
            (16, 48),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        (
            (1, 1, 224, 320),
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (4, 4),
            (64, 96),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        (
            (1, 1, 2048, 512),
            ttnn.TILE_LAYOUT,
            ttnn.bfloat8_b,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 8),
            (32, 512),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 4096, 256),
            ttnn.TILE_LAYOUT,
            ttnn.bfloat8_b,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 4),
            (128, 256),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 128, 4096),
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (8, 8),
            (128, 64),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 512, 64),
            ttnn.TILE_LAYOUT,
            ttnn.float32,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (4, 4),
            (32, 64),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        (
            (1, 1, 64, 8192),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 4),
            (2, 8192),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 1, 64, 8192),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (8, 8),
            (64, 128),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        (
            (1, 1, 4096, 128),
            ttnn.TILE_LAYOUT,
            ttnn.float32,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 8),
            (64, 128),
            ttnn.L1_MEMORY_CONFIG,
        ),
        (
            (1, 32, 32, 256),
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (8, 4),
            (32, 256),
            ttnn.L1_MEMORY_CONFIG,
        ),
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_sharded_to_interleaved_exact(
    device, tensor_shape, layout, dtype, memory_layout, grid, shard_shape, output_mem_config, shard_orientation
):
    torch.manual_seed(0)
    torch_input = torch.randn(tensor_shape, dtype=torch.bfloat16)
    shard_spec = ttnn.ShardSpec(_grid(*grid), shard_shape, shard_orientation)
    sharded_mem_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)
    sharded = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=sharded_mem_config)

    expected = ttnn.to_torch(sharded)
    for _ in range(2):
        output = ttnn.sharded_to_interleaved(sharded, output_mem_config)
        assert_equal(expected, ttnn.to_torch(output))


# _S2I_SHAPE has 2 * 2 * 64 = 256 rows of width 128. Shard shape and core grid size (x, y) of each shard layout.
_S2I_SHAPE = (2, 2, 64, 128)
_S2I_SHARDS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((64, 128), (4, 1)),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((256, 64), (2, 1)),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((128, 64), (2, 2)),
}


def _s2i_sharded_memory_config(memory_layout, buffer_type):
    shard_shape, (grid_x, grid_y) = _S2I_SHARDS[memory_layout]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    return ttnn.MemoryConfig(
        memory_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.sharded_to_interleaved, label="Output")
)
@pytest.mark.parametrize("memory_layout, buffer_type", docstring_sharded_params(ttnn.sharded_to_interleaved, "Input"))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.sharded_to_interleaved))
def test_sharded_to_interleaved_docstring_supported_inputs(
    dtype, layout, memory_layout, buffer_type, output_buffer_type, device
):
    """Copies a sharded input of every dtype, layout and shard layout the ttnn.sharded_to_interleaved docstring lists
    into every interleaved output it lists, and into the default DRAM output."""
    check_readable(dtype, layout, memory_layout, buffer_type, output_buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input(_S2I_SHAPE, dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=_s2i_sharded_memory_config(memory_layout, buffer_type),
    )
    memory_config = interleaved_memory_config(output_buffer_type)
    outputs = [ttnn.sharded_to_interleaved(input_tensor, memory_config)]
    if output_buffer_type == ttnn.BufferType.DRAM:
        outputs.append(ttnn.sharded_to_interleaved(input_tensor))

    expected = ttnn.to_torch(input_tensor)
    for output in outputs:
        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config() == memory_config
        assert_exact(expected, ttnn.to_torch(output))


@pytest.mark.parametrize(
    "output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.sharded_to_interleaved, label="Output")
)
@pytest.mark.parametrize("memory_layout, buffer_type", docstring_sharded_params(ttnn.sharded_to_interleaved, "Input"))
@pytest.mark.parametrize("dtype, layout", docstring_blackhole_dtype_layout_params(ttnn.sharded_to_interleaved))
def test_sharded_to_interleaved_docstring_blackhole_inputs(
    dtype, layout, memory_layout, buffer_type, output_buffer_type, device
):
    """Copies a sharded input of each dtype the ttnn.sharded_to_interleaved docstring lists for Blackhole, in every
    shard layout it lists, into every interleaved output it lists and into the default DRAM output. The sharded input
    is made from an interleaved L1 tensor. Values are compared after a conversion to FLOAT32 on host, which holds every
    FP8_E4M3 value."""
    check_readable(dtype, layout, memory_layout, buffer_type, output_buffer_type)
    if not is_blackhole():
        pytest.skip("the docstring lists these dtypes for Blackhole")

    def read(tensor):
        return ttnn.to_torch(ttnn.to_dtype(tensor.cpu(), ttnn.float32))

    interleaved = ttnn.from_torch(
        full_range_input(_S2I_SHAPE, dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    input_tensor = ttnn.to_memory_config(interleaved, _s2i_sharded_memory_config(memory_layout, buffer_type))
    expected = read(interleaved)
    ttnn.deallocate(interleaved)
    memory_config = interleaved_memory_config(output_buffer_type)
    outputs = [ttnn.sharded_to_interleaved(input_tensor, memory_config)]
    if output_buffer_type == ttnn.BufferType.DRAM:
        outputs.append(ttnn.sharded_to_interleaved(input_tensor))

    assert_exact(expected, read(input_tensor))
    for output in outputs:
        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config() == memory_config
        assert_exact(expected, read(output))


@pytest.mark.parametrize(
    "output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.sharded_to_interleaved, label="Output")
)
@pytest.mark.parametrize(
    "input_dtype, output_dtype", docstring_dtype_conversion_params(ttnn.sharded_to_interleaved, "input", "output")
)
def test_sharded_to_interleaved_docstring_output_dtype(input_dtype, output_dtype, output_buffer_type, device):
    """Converts a HEIGHT_SHARDED TILE input to each output dtype the ttnn.sharded_to_interleaved docstring lists for
    an input of another dtype, into every interleaved output it lists. The input values are exact in both dtypes and
    hold no NaN, so the output keeps them. Zeros are compared by value."""
    check_readable(input_dtype, output_dtype, output_buffer_type)
    input_tensor = ttnn.from_torch(
        convertible_input(_S2I_SHAPE, input_dtype, output_dtype),
        dtype=input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_s2i_sharded_memory_config(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1),
    )
    memory_config = interleaved_memory_config(output_buffer_type)
    output = ttnn.sharded_to_interleaved(input_tensor, memory_config, output_dtype)

    assert output.dtype == output_dtype
    assert output.layout == ttnn.TILE_LAYOUT
    assert output.memory_config() == memory_config
    assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output), signed_zeros=False)
