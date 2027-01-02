# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest

import torch

import ttnn

from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_blackhole_dtype_layout_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


@pytest.mark.parametrize(
    "layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "input_shape, dim",
    [
        ((), 0),
        ((), -1),
        ((1), 0),
        ((19), 0),
        ((1, 19), 0),
        ((1, 32, 16), 0),
        ((1, 1, 24576), 0),
        ((1, 1, 1, 30), 2),
        ((1, 1, 1, 256), 2),
        ((1, 1, 1, 30), -1),
        ((1, 1, 1, 256), -1),
        ((1, 1, 480, 640), 1),
        ((3, 50, 1, 1, 768), -2),
        ((3, 197, 1, 1, 768), -2),
        ((3, 50, 1, 1, 1024), -2),
        ((3, 197, 1, 1, 1024), -2),
        ((3, 1370, 1, 1, 1280), -2),
    ],
)
def test_squeeze(device, input_shape, dim, layout):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_squeeze_tensor = torch.squeeze(torch_input_tensor, dim)
    tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    tt_squeeze_tensor = ttnn.squeeze(tt_input_tensor, dim)
    ttnn_squeeze_tensor = ttnn.to_torch(tt_squeeze_tensor)
    assert ttnn_squeeze_tensor.shape == torch_squeeze_tensor.shape
    assert torch.allclose(ttnn_squeeze_tensor, torch_squeeze_tensor)


@pytest.mark.parametrize(
    "layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "input_shape",
    [
        (),
        (1,),
        (1, 2),
        (1, 32, 16),
        (1, 1, 1, 256),
        (1, 1, 480, 640),
        (3, 1, 1, 1, 1280),
    ],
)
def test_squeeze_default(device, input_shape, layout):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_squeeze_tensor = torch.squeeze(torch_input_tensor)
    tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    ttnn_squeeze_tensor = ttnn.squeeze(tt_input_tensor)
    ttnn_squeeze_tensor = ttnn.to_torch(ttnn_squeeze_tensor)
    assert ttnn_squeeze_tensor.shape == torch_squeeze_tensor.shape
    assert torch.allclose(ttnn_squeeze_tensor, torch_squeeze_tensor)


@pytest.mark.parametrize(
    "layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "input_shape, dims",
    [
        ((), []),
        ((), [-1]),
        ((1,), [0]),
        ((1, 2), [0]),
        ((1, 1, 1, 256), []),
        ((1, 1, 1, 256), [0, 1]),
        ((1, 1, 1, 256), [-4, -3]),
        ((1, 1, 480, 640), [0, 1]),
        ((3, 1, 1, 1, 1280), [1, 2, 3]),
    ],
)
def test_squeeze_multiple_dims(device, input_shape, dims, layout):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_squeeze_tensor = torch.squeeze(torch_input_tensor, list(dims))
    tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    tt_squeeze_tensor = ttnn.squeeze(tt_input_tensor, list(dims))
    tt_squeeze_tensor = ttnn.to_torch(tt_squeeze_tensor)
    assert tt_squeeze_tensor.shape == torch_squeeze_tensor.shape
    assert torch.allclose(tt_squeeze_tensor, torch_squeeze_tensor)


@pytest.mark.parametrize(
    "layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "input_shape, dims, expected_exception, expected_message",
    [
        ((1, 1, 1, 256), [4], RuntimeError, "Dimension out of range"),  # Out of range positive index
        ((1, 1, 1, 256), [-5], RuntimeError, "Dimension out of range"),  # Out of range negative index
        ((1, 1, 1, 256), [0, 0], RuntimeError, "appears multiple times"),  # Duplicate indices
        (
            (1, 1, 1, 256),
            [0, -4],
            RuntimeError,
            "appears multiple times",
        ),  # Duplicate indices (positive and negative)
    ],
)
def test_squeeze_error_cases(device, input_shape, dims, expected_exception, expected_message, layout, expect_error):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    with expect_error(expected_exception, expected_message):
        ttnn.squeeze(input_tensor, dims)


# This test verifies that padded_shape of tensor after squeezing is properly updated
@pytest.mark.parametrize(
    "layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "input_shape, dims",
    [
        ((1, 1, 1, 256), [0, 1]),
        ((1, 1, 480, 640), [0]),
        ((3, 1, 1, 1, 1280), [1, 2, 3]),
    ],
)
def test_squeeze_padded_shape_integrity(device, input_shape, dims, layout):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)

    tt_squeeze_tensor = ttnn.squeeze(tt_input_tensor, dims)
    new_tensor = ttnn.empty(tt_squeeze_tensor.shape, layout=layout, device=device, dtype=ttnn.bfloat16)
    assert tt_squeeze_tensor.padded_shape == new_tensor.padded_shape


_BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)

# Caption of the ttnn.squeeze docstring table of dtypes and layouts supported only when the output is a view: every
# removed dim before the last two, or before the last one for a ROW_MAJOR input.
_VIEW_CAPTION = "Also supported when the output is a view"

# Each form of `dim` for an input of shape (1, 3, 1, 50, 64): the dim of size 3 is kept, negative dims count from the
# last, and none of these removes one of the last two dims.
_VIEW_DIMS = (None, 0, -3, 1, [0, 2], [-5, 1, -3])


def _one_exponent_input(shape, seed=0):
    """Values in +-[1, 2) for a block float. They share one exponent, so values an op moves into another block of the
    tile come back exactly."""
    torch.manual_seed(seed)
    magnitude = 1 + torch.rand(shape)
    return torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)


def _docstring_shard_layouts(op):
    """One ``pytest.param(memory_layout)`` per shard layout the docstring's ``- Sharded:`` Memory Support item names
    before " in L1". Any other name there fails the test."""
    try:
        line = next(line.strip() for line in op.__doc__.splitlines() if line.strip().startswith("- Sharded:"))
        names = [name.strip() for name in re.split(r",| and ", line[len("- Sharded:") :].split(" in L1", 1)[0])]
        unknown = [name for name in names if name not in ("HEIGHT_SHARDED", "WIDTH_SHARDED", "BLOCK_SHARDED")]
        assert not unknown, f"not a shard layout: {unknown} on {line!r}"
        return [pytest.param(getattr(ttnn.TensorMemoryLayout, name), id=name) for name in names]
    except Exception as error:
        reason = UnreadableDocstring(f"could not read the Sharded Memory Support item from the {op} docstring: {error}")
        return [pytest.param(reason, id="docstring-unreadable")]


def _assert_row_major_view(dtype, layout, memory_config, device, read=ttnn.to_torch, x=None):
    """Removing the second-to-last dim keeps the last dim, so for a ROW_MAJOR input the output is a view too."""
    if layout != ttnn.ROW_MAJOR_LAYOUT:
        return
    x = full_range_input((2, 3, 1, 64), dtype) if x is None else x
    input_tensor = _sharded_input(x, dtype, layout, memory_config, device)
    output = _assert_squeeze_like_torch(input_tensor, -2, read)
    assert output.buffer_address() == input_tensor.buffer_address()


def _assert_squeeze_like_torch(input_tensor, dim, read=ttnn.to_torch):
    """Squeezes ``input_tensor`` and checks the output against ``torch.squeeze`` of the input's values, read before the
    squeeze, and the input's dtype, layout and memory configuration. ``read`` brings a tensor's values to host."""
    expected = read(input_tensor)
    expected = torch.squeeze(expected) if dim is None else torch.squeeze(expected, dim)
    output = ttnn.squeeze(input_tensor, dim)

    assert output.dtype == input_tensor.dtype
    assert output.layout == input_tensor.layout
    assert output.memory_config().memory_layout == input_tensor.memory_config().memory_layout
    assert output.memory_config().buffer_type == input_tensor.memory_config().buffer_type
    assert output.memory_config().shard_spec == input_tensor.memory_config().shard_spec
    assert_exact(expected, read(output))
    return output


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.squeeze))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.squeeze))
def test_squeeze_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.squeeze docstring lists, with each form of
    ``dim``, and removes the last dim and the second-to-last dim."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    x = full_range_input((1, 3, 1, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _VIEW_DIMS:
        output = _assert_squeeze_like_torch(input_tensor, dim)
        assert output.buffer_address() == input_tensor.buffer_address()

    # A rank-0 input has no dims to remove: dim 0 and -1, and no dim, return it unchanged.
    x = full_range_input((64,), dtype)[:1].reshape(())
    scalar = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in (None, 0, -1):
        output = _assert_squeeze_like_torch(scalar, dim)
        assert list(output.shape) == []
        assert output.buffer_address() == scalar.buffer_address()

    # Removing the last dim, or the second-to-last dim of a TILE input, moves data. Removing the last dim regroups
    # block-float values, so block floats get values with one exponent.
    for shape, dim in (((2, 50, 1), -1), ((2, 1, 64), -2)):
        x = _one_exponent_input(shape) if dtype in _BLOCK_FLOATS else full_range_input(shape, dtype)
        input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        _assert_squeeze_like_torch(input_tensor, dim)
    _assert_row_major_view(dtype, layout, memory_config, device)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.squeeze))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.squeeze, caption=_VIEW_CAPTION))
def test_squeeze_docstring_view_inputs(dtype, layout, buffer_type, device):
    """Runs the dtypes and layouts the ttnn.squeeze docstring supports when the output is a view, on each interleaved
    buffer type it lists, with each form of ``dim``, and for a ROW_MAJOR input removes the second-to-last dim too."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    x = full_range_input((1, 3, 1, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _VIEW_DIMS:
        output = _assert_squeeze_like_torch(input_tensor, dim)
        assert output.buffer_address() == input_tensor.buffer_address()
    _assert_row_major_view(dtype, layout, memory_config, device)


def _sharded_input(x, dtype, layout, memory_config, device):
    """``x`` on ``device`` with ``memory_config``. A sharded FP8_E4M3 input goes through an interleaved L1 tensor,
    since the host conversion writes FP8_E4M3 into interleaved layouts only."""
    if dtype != ttnn.fp8_e4m3 or not memory_config.is_sharded():
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    interleaved = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    return ttnn.to_memory_config(interleaved, memory_config)


_SHARDED_INPUTS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((1, 2, 1, 64, 32), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.HEIGHT),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((1, 2, 1, 32, 128), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.WIDTH),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((1, 2, 1, 32, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK),
}


# Row-major inputs for the second-to-last dim: (2, 4, 1, 64) holds 8 rows of 64.
_SHARDED_ROW_MAJOR_VIEW_INPUTS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((2, 4, 1, 64), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.HEIGHT),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((2, 4, 1, 128), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.WIDTH),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((2, 4, 1, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK),
}


@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.squeeze)
    + docstring_dtype_layout_params(ttnn.squeeze, caption=_VIEW_CAPTION)
    + docstring_blackhole_dtype_layout_params(ttnn.squeeze),
)
@pytest.mark.parametrize("memory_layout", _docstring_shard_layouts(ttnn.squeeze))
def test_squeeze_docstring_sharded_inputs(memory_layout, dtype, layout, device):
    """An L1 input of each shard layout the ttnn.squeeze docstring names, in each dtype and layout it lists (its two
    tables, and the Blackhole dtypes on Blackhole), gives a view with the input's memory configuration: every removed
    dim before the last two, and for a ROW_MAJOR input the second-to-last dim too."""
    check_readable(memory_layout, dtype, layout)
    read = ttnn.to_torch
    if dtype == ttnn.fp8_e4m3:
        if not is_blackhole():
            pytest.skip("the docstring lists FP8_E4M3 for Blackhole")

        def read(tensor):
            return ttnn.to_torch(ttnn.to_dtype(tensor.cpu(), ttnn.float32))

    shape, core_grid, strategy = _SHARDED_INPUTS[memory_layout]
    sharded = ttnn.create_sharded_memory_config(shape, core_grid, strategy)
    input_tensor = _sharded_input(full_range_input(shape, dtype), dtype, layout, sharded, device)
    for dim in (None, 0, [0, -3]):
        output = _assert_squeeze_like_torch(input_tensor, dim, read)
        assert output.buffer_address() == input_tensor.buffer_address()
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        shape, core_grid, strategy = _SHARDED_ROW_MAJOR_VIEW_INPUTS[memory_layout]
        sharded = ttnn.create_sharded_memory_config(shape, core_grid, strategy)
        _assert_row_major_view(dtype, layout, sharded, device, read, x=full_range_input(shape, dtype))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.squeeze))
@pytest.mark.parametrize("dtype, layout", docstring_blackhole_dtype_layout_params(ttnn.squeeze))
def test_squeeze_docstring_blackhole_inputs(dtype, layout, buffer_type, device):
    """Runs the dtypes the ttnn.squeeze docstring lists for Blackhole, on each interleaved buffer type it lists, with
    each form of ``dim`` that removes only dims before the last two. Values are compared after a conversion to FLOAT32
    on host, which holds every FP8_E4M3 value."""
    check_readable(dtype, layout, buffer_type)
    if not is_blackhole():
        pytest.skip("the docstring lists these dtypes for Blackhole")

    def read(tensor):
        return ttnn.to_torch(ttnn.to_dtype(tensor.cpu(), ttnn.float32))

    memory_config = interleaved_memory_config(buffer_type)
    torch.manual_seed(0)
    x = full_range_input((1, 3, 1, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _VIEW_DIMS:
        output = _assert_squeeze_like_torch(input_tensor, dim, read)
        assert output.buffer_address() == input_tensor.buffer_address()
    _assert_row_major_view(dtype, layout, memory_config, device, read)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.int32, ttnn.bfloat8_b])
@pytest.mark.parametrize(
    "input_shape, dim",
    [
        ((5, 1), 1),
        ((40, 1), -1),
        ((3, 1, 40), 1),
        ((2, 40, 1), 2),
        ((2, 3, 1, 40), 2),
        ((5, 1, 1), 1),
        ((5, 1, 1), None),
        ((1, 40), 0),
        ((1, 40, 50), 0),
        ((40, 1, 64), 1),
        ((1, 1), None),
    ],
)
def test_squeeze_host_tile(dtype, input_shape, dim):
    """A host TILE squeeze that removes one of the last two dims keeps the values where torch.squeeze puts them."""
    if dtype == ttnn.bfloat8_b:
        x = _one_exponent_input(input_shape)
    else:
        # The extra leading dim lets full_range_input build shapes that hold a single value.
        x = full_range_input((32, *input_shape), dtype)[0]
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    _assert_squeeze_like_torch(input_tensor, dim)
