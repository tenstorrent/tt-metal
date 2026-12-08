# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.python_api_testing.sweep_tests.ttnn_pytorch_ops import tilize_with_zero_padding
from tests.ttnn.utils_for_testing import assert_equal
from tt_py_test_utils_common.utility_functions import is_quasar
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
    docstring_dtype_conversion_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_quasar_dtypes,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)

shapes = [[[1, 1, 30, 32]], [[3, 1, 315, 384]], [[1, 1, 100, 7104]]]


@pytest.mark.parametrize("input_shapes", shapes)
@pytest.mark.parametrize(
    "tilize_with_zero_padding_args",
    (
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        },
    ),
)
def test_tilize_with_zero_padding_test(input_shapes, tilize_with_zero_padding_args, device, function_level_defaults):
    shape = input_shapes[0]
    torch_input = (torch.rand(shape) * 200 - 100).to(torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=tilize_with_zero_padding_args["dtype"][0],
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=tilize_with_zero_padding_args["input_mem_config"][0],
    )
    tt_output = ttnn.tilize_with_zero_padding(
        tt_input, memory_config=tilize_with_zero_padding_args["output_mem_config"]
    )
    torch_output = tt_output.cpu().to_torch_with_padded_shape()

    torch_golden = tilize_with_zero_padding(torch_input)
    assert_equal(torch_golden, torch_output)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.tilize_with_zero_padding))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tilize_with_zero_padding))
@pytest.mark.parametrize(
    "input_shape",
    [
        (2, 3, 50, 70),  # pads both of the last two dimensions
        (2, 50, 64),  # pads only the second-to-last dimension
        (1, 1, 40, 2000),  # a last dimension of more than 1024
        (2, 2, 2, 50, 50),  # rank 5
        (100,),  # rank 1
    ],
    ids=["height_and_width", "height", "wide", "rank5", "rank1"],
)
def test_tilize_with_zero_padding_docstring_supported_inputs(
    input_shape, dtype, layout, buffer_type, device, expect_error
):
    """Runs every dtype, layout and interleaved buffer type the ttnn.tilize_with_zero_padding docstring lists.

    The data must come back unchanged. For inputs of rank 2 or more, the padded shape must be the input's padded shape
    with the last two dimensions rounded up to multiples of 32, and the padding must hold zeros. BFLOAT16 inputs leave out NaN, as the
    docstring requires, and -0.0 as well. On Quasar, an input that the docstring's Quasar rule leaves out must raise.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input(input_shape, dtype, nan=dtype != ttnn.bfloat16, negative_zero=dtype != ttnn.bfloat16),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    if is_quasar() and dtype not in docstring_quasar_dtypes(ttnn.tilize_with_zero_padding, "input"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_zero_padding(input_tensor)
        return
    output = ttnn.tilize_with_zero_padding(input_tensor)

    assert output.layout == ttnn.TILE_LAYOUT
    assert output.dtype == dtype
    assert output.memory_config() == memory_config
    assert list(output.shape) == list(input_shape)
    input_values = ttnn.to_torch(input_tensor).to(torch.float64)
    if len(input_shape) < 2:
        # The docstring states the padded shape only for inputs of rank 2 or more.
        assert_exact(input_values, ttnn.to_torch(output))
        return
    input_padded_shape = list(input_tensor.padded_shape)
    padded_shape = [*input_padded_shape[:-2], *((size + 31) // 32 * 32 for size in input_padded_shape[-2:])]
    assert list(output.padded_shape) == padded_shape
    expected = torch.zeros(padded_shape, dtype=torch.float64)
    expected[tuple(slice(0, size) for size in input_shape)] = input_values
    assert_exact(expected, ttnn.from_device(output).to_torch_with_padded_shape())


@pytest.mark.parametrize(
    "input_dtype, output_dtype", docstring_dtype_conversion_params(ttnn.tilize_with_zero_padding, "input", "output")
)
def test_tilize_with_zero_padding_docstring_dtype_conversions(input_dtype, output_dtype, device, expect_error):
    """Runs each output dtype the ttnn.tilize_with_zero_padding docstring lists for an input of another dtype, with values that both
    dtypes hold exactly and no NaN or -0.0. On Quasar, an output that the docstring's Quasar rule leaves out must
    raise."""
    check_readable(input_dtype, output_dtype)
    shape = (2, 3, 50, 70)
    input_tensor = ttnn.from_torch(
        convertible_input(shape, input_dtype, output_dtype),
        dtype=input_dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    if is_quasar() and output_dtype not in docstring_quasar_dtypes(ttnn.tilize_with_zero_padding, "output"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_zero_padding(input_tensor, output_dtype=output_dtype)
        return
    output = ttnn.tilize_with_zero_padding(input_tensor, output_dtype=output_dtype)

    assert output.dtype == output_dtype
    assert output.layout == ttnn.TILE_LAYOUT
    assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output))


# Every shard grid is the two cores (0, 0) and (1, 0), so the cases also run on a 2x1 worker grid. A (2, 50, 128) input is
# 100 x 128 as a 2D tensor. Its WIDTH_SHARDED and BLOCK_SHARDED shards are 64 values wide, a multiple of every buffer's
# alignment for each listed dtype.
_SHARD_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
_SHARDED_INPUT_SHAPE = (2, 50, 128)
_INPUT_SHARD_SHAPES = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: (50, 128),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: (100, 64),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: (100, 64),
}
# A (2, 50, 100) input pads both of its last two dimensions, to (2, 64, 128): 128 x 128 as a 2D tensor.
_SHARDED_OUTPUT_INPUT_SHAPE = (2, 50, 100)
_OUTPUT_SHARD_SHAPES = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: (64, 128),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: (128, 64),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: (128, 64),
}


def _check_zero_padded(input_tensor, output, dtype, memory_config):
    """The output is TILE, keeps the dtype, uses memory_config, and holds the input's values with zeros in the padding of
    the last two dimensions."""
    assert output.layout == ttnn.TILE_LAYOUT
    assert output.dtype == dtype
    assert output.memory_config() == memory_config
    input_shape = list(input_tensor.shape)
    assert list(output.shape) == input_shape
    padded_shape = [*input_shape[:-2], *((size + 31) // 32 * 32 for size in input_shape[-2:])]
    assert list(output.padded_shape) == padded_shape
    expected = torch.zeros(padded_shape, dtype=torch.float64)
    expected[tuple(slice(0, size) for size in input_shape)] = ttnn.to_torch(input_tensor).to(torch.float64)
    assert_exact(expected, ttnn.from_device(output).to_torch_with_padded_shape())


@pytest.mark.parametrize(
    "memory_layout, buffer_type", docstring_sharded_params(ttnn.tilize_with_zero_padding, "Sharded input")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tilize_with_zero_padding))
def test_tilize_with_zero_padding_docstring_sharded_inputs(
    memory_layout, buffer_type, dtype, layout, device, expect_error
):
    """Runs every dtype and layout the ttnn.tilize_with_zero_padding docstring lists on each shard layout and buffer
    type of its Sharded input item, with a DRAM interleaved output. The padded height must hold zeros. On Quasar, an
    input that the docstring's Quasar rule leaves out must raise."""
    check_readable(memory_layout, buffer_type, dtype, layout)
    shard_spec = ttnn.ShardSpec(_SHARD_GRID, _INPUT_SHARD_SHAPES[memory_layout], ttnn.ShardOrientation.ROW_MAJOR)
    input_tensor = ttnn.from_torch(
        full_range_input(_SHARDED_INPUT_SHAPE, dtype, nan=dtype != ttnn.bfloat16, negative_zero=dtype != ttnn.bfloat16),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.MemoryConfig(memory_layout, buffer_type, shard_spec),
    )
    if is_quasar() and dtype not in docstring_quasar_dtypes(ttnn.tilize_with_zero_padding, "input"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_zero_padding(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return
    output = ttnn.tilize_with_zero_padding(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    _check_zero_padded(input_tensor, output, dtype, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "memory_layout, buffer_type", docstring_sharded_params(ttnn.tilize_with_zero_padding, "Sharded output")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tilize_with_zero_padding))
def test_tilize_with_zero_padding_docstring_sharded_outputs(
    memory_layout, buffer_type, dtype, layout, device, expect_error
):
    """Runs every dtype and layout the ttnn.tilize_with_zero_padding docstring lists from a DRAM interleaved input to
    each shard layout and buffer type of its Sharded output item. Both of the last two dimensions are padded, and the
    padding must hold zeros. On Quasar, an input that the docstring's Quasar rule leaves out must raise."""
    check_readable(memory_layout, buffer_type, dtype, layout)
    shard_spec = ttnn.ShardSpec(_SHARD_GRID, _OUTPUT_SHARD_SHAPES[memory_layout], ttnn.ShardOrientation.ROW_MAJOR)
    memory_config = ttnn.MemoryConfig(memory_layout, buffer_type, shard_spec)
    input_tensor = ttnn.from_torch(
        full_range_input(
            _SHARDED_OUTPUT_INPUT_SHAPE, dtype, nan=dtype != ttnn.bfloat16, negative_zero=dtype != ttnn.bfloat16
        ),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if is_quasar() and dtype not in docstring_quasar_dtypes(ttnn.tilize_with_zero_padding, "input"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_zero_padding(input_tensor, memory_config=memory_config)
        return
    output = ttnn.tilize_with_zero_padding(input_tensor, memory_config=memory_config)

    _check_zero_padded(input_tensor, output, dtype, memory_config)
