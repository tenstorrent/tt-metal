# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest

import torch

import ttnn

from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_blackhole_dtype_layout_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


@pytest.mark.parametrize(
    "input_shape, dim, layout",
    [
        ((1, 1, 253), 2, ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 253), -2, ttnn.ROW_MAJOR_LAYOUT),
        ((1, 253), 1, ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 253), -2, ttnn.TILE_LAYOUT),
        ((1, 253), 1, ttnn.TILE_LAYOUT),
        ((57, 83), 1, ttnn.TILE_LAYOUT),
        ((123, 259), -2, ttnn.TILE_LAYOUT),
        ((57, 83), 1, ttnn.ROW_MAJOR_LAYOUT),
        ((123, 259), -2, ttnn.ROW_MAJOR_LAYOUT),
        ((8732,), 1, ttnn.ROW_MAJOR_LAYOUT),
        ((8732,), -1, ttnn.ROW_MAJOR_LAYOUT),
        ((8732,), 0, ttnn.ROW_MAJOR_LAYOUT),
    ],
)
def test_unsqueeze(device, input_shape, dim, layout):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_unsqueeze_tensor = torch.unsqueeze(torch_input_tensor, dim)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    ttnn_output = ttnn.unsqueeze(input_tensor, dim)
    torch_output_tensor = ttnn.to_torch(ttnn_output)
    assert torch.allclose(torch_output_tensor, torch_unsqueeze_tensor)


@pytest.mark.parametrize(
    "input_shape, dim, layout",
    [
        ((1, 1, 253), 4, ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 253), -5, ttnn.ROW_MAJOR_LAYOUT),
    ],
)
def test_invalid_cases(device, input_shape, dim, layout, expect_error):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    with expect_error(RuntimeError, r"Dimension out of range"):
        ttnn.unsqueeze(input_tensor, dim)


# Caption of the ttnn.unsqueeze docstring table of dtypes and layouts supported only when the output is a view: the new
# dim before the last two of the output, or right before the last one for a ROW_MAJOR input, a rank-1 input or an input
# whose second-to-last dim is 1.
_VIEW_CAPTION = "Also supported when the output is a view"

# For a rank-3 input: dims that put the new dim before the last two of the output, and dims that make it one of them.
_VIEW_DIMS = (0, 1, -4, -3)
_LAST_TWO_DIMS = (2, 3, -2, -1)
# The new dim second-to-last keeps the last dim, so for a ROW_MAJOR input the output is a view too.
_ROW_MAJOR_VIEW_DIMS = (2, -2)


# Inputs whose second-to-last dim is 1, and a rank-1 input, with the dims that put the new dim right before the last
# one: the output keeps the input's last two dims, so it is a view in either layout. 50 isn't a tile multiple.
_SECOND_TO_LAST_ONE_INPUTS = (((3, 1, 64), (2, -2)), ((1, 1, 50), (2, -2)), ((64,), (0, -2)))


def _view_dims(layout):
    return _VIEW_DIMS + (_ROW_MAJOR_VIEW_DIMS if layout == ttnn.ROW_MAJOR_LAYOUT else ())


def _assert_second_to_last_one_views(dtype, layout, memory_config, device, read=ttnn.to_torch):
    """Inserts the new dim right before the last one of inputs whose second-to-last dim is 1, and of a rank-1 input,
    and checks each output against torch and that it shares the input's buffer."""
    for shape, dims in _SECOND_TO_LAST_ONE_INPUTS:
        x = full_range_input(shape, dtype)
        input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        for dim in dims:
            output = _assert_unsqueeze_like_torch(input_tensor, dim, read)
            assert output.buffer_address() == input_tensor.buffer_address()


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


def _assert_unsqueeze_like_torch(input_tensor, dim, read=ttnn.to_torch):
    """Unsqueezes ``input_tensor`` and checks the output against ``torch.unsqueeze`` of the input's values, read before
    the unsqueeze, and the input's dtype, layout and memory configuration. ``read`` brings a tensor's values to host."""
    expected = torch.unsqueeze(read(input_tensor), dim)
    output = ttnn.unsqueeze(input_tensor, dim)

    assert output.dtype == input_tensor.dtype
    assert output.layout == input_tensor.layout
    assert output.memory_config().memory_layout == input_tensor.memory_config().memory_layout
    assert output.memory_config().buffer_type == input_tensor.memory_config().buffer_type
    assert output.memory_config().shard_spec == input_tensor.memory_config().shard_spec
    assert_exact(expected, read(output))
    return output


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.unsqueeze))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.unsqueeze))
def test_unsqueeze_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.unsqueeze docstring lists, inserting the new dim
    at each position, with positive and negative ``dim``."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    x = full_range_input((3, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _VIEW_DIMS:
        output = _assert_unsqueeze_like_torch(input_tensor, dim)
        assert output.buffer_address() == input_tensor.buffer_address()

    # A new last dim, or a new second-to-last dim of a TILE input, moves data. Each block-float value then stays in
    # its block of 16, or gets a block of its own, so block floats keep their values. A new second-to-last dim of a
    # ROW_MAJOR input is a view.
    for dim in _LAST_TWO_DIMS:
        output = _assert_unsqueeze_like_torch(input_tensor, dim)
        if dim in _view_dims(layout):
            assert output.buffer_address() == input_tensor.buffer_address()
    _assert_second_to_last_one_views(dtype, layout, memory_config, device)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.unsqueeze))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.unsqueeze, caption=_VIEW_CAPTION))
def test_unsqueeze_docstring_view_inputs(dtype, layout, buffer_type, device):
    """Runs the dtypes and layouts the ttnn.unsqueeze docstring supports when the output is a view, on each interleaved
    buffer type it lists: the new dim before the last two of the output, or second-to-last for a ROW_MAJOR input, a
    rank-1 input or an input whose second-to-last dim is 1."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    x = full_range_input((3, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _view_dims(layout):
        output = _assert_unsqueeze_like_torch(input_tensor, dim)
        assert output.buffer_address() == input_tensor.buffer_address()
    _assert_second_to_last_one_views(dtype, layout, memory_config, device)


def _sharded_input(x, dtype, layout, memory_config, device):
    """``x`` on ``device`` with ``memory_config``. A sharded FP8_E4M3 input goes through an interleaved L1 tensor,
    since the host conversion writes FP8_E4M3 into interleaved layouts only."""
    if dtype != ttnn.fp8_e4m3 or not memory_config.is_sharded():
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    interleaved = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    return ttnn.to_memory_config(interleaved, memory_config)


_SHARDED_INPUTS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((2, 64, 32), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.HEIGHT),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((2, 32, 128), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.WIDTH),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((2, 32, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK),
}

# TILE inputs whose second-to-last dim is 1, sharded over their padded shape, one tile row per batch. ROW_MAJOR inputs
# take the second-to-last dim as a view in any shape, which _SHARDED_INPUTS already covers.
_SHARDED_SECOND_TO_LAST_ONE_INPUTS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((2, 1, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((2, 1, 128), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.WIDTH),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((2, 1, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK),
}


@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.unsqueeze)
    + docstring_dtype_layout_params(ttnn.unsqueeze, caption=_VIEW_CAPTION)
    + docstring_blackhole_dtype_layout_params(ttnn.unsqueeze),
)
@pytest.mark.parametrize("memory_layout", _docstring_shard_layouts(ttnn.unsqueeze))
def test_unsqueeze_docstring_sharded_inputs(memory_layout, dtype, layout, device):
    """An L1 input of each shard layout the ttnn.unsqueeze docstring names, in each dtype and layout it lists (its two
    tables, and the Blackhole dtypes on Blackhole), gives a view with the input's memory configuration: the new dim
    before the last two of the output, or second-to-last for a ROW_MAJOR input or an input whose second-to-last dim is
    1."""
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
    for dim in _view_dims(layout):
        output = _assert_unsqueeze_like_torch(input_tensor, dim, read)
        assert output.buffer_address() == input_tensor.buffer_address()

    if layout == ttnn.TILE_LAYOUT:
        shape, core_grid, strategy = _SHARDED_SECOND_TO_LAST_ONE_INPUTS[memory_layout]
        sharded = ttnn.create_sharded_memory_config((shape[0], 32, shape[2]), core_grid, strategy)
        input_tensor = _sharded_input(full_range_input(shape, dtype), dtype, layout, sharded, device)
        for dim in (2, -2):
            output = _assert_unsqueeze_like_torch(input_tensor, dim, read)
            assert output.buffer_address() == input_tensor.buffer_address()


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.unsqueeze))
@pytest.mark.parametrize("dtype, layout", docstring_blackhole_dtype_layout_params(ttnn.unsqueeze))
def test_unsqueeze_docstring_blackhole_inputs(dtype, layout, buffer_type, device):
    """Runs the dtypes the ttnn.unsqueeze docstring lists for Blackhole, on each interleaved buffer type it lists, with
    the new dim before the last two of the output. Values are compared after a conversion to FLOAT32 on host, which
    holds every FP8_E4M3 value."""
    check_readable(dtype, layout, buffer_type)
    if not is_blackhole():
        pytest.skip("the docstring lists these dtypes for Blackhole")

    def read(tensor):
        return ttnn.to_torch(ttnn.to_dtype(tensor.cpu(), ttnn.float32))

    memory_config = interleaved_memory_config(buffer_type)
    x = full_range_input((3, 50, 64), dtype)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    for dim in _view_dims(layout):
        output = _assert_unsqueeze_like_torch(input_tensor, dim, read)
        assert output.buffer_address() == input_tensor.buffer_address()
    _assert_second_to_last_one_views(dtype, layout, memory_config, device, read)
