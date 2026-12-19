# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import ttnn

from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact

_INPUT_TABLE = "Supported dtypes and layouts for input and source tensor values"
_INDEX_TABLE = "Supported dtypes and layouts for index tensor values"

# (input shape, index and source shape, dim): ranks 1 to 5, sizes that are not multiples of 32, and the last dim as well
# as outer ones. Index values repeat along dim, so several source values add into the same position.
_CASES = [
    ((70,), (40,), 0),
    ((37, 70), (37, 50), -1),
    ((2, 37, 70), (2, 20, 70), 1),
    ((2, 3, 37, 70), (2, 3, 37, 50), -1),
    ((2, 2, 3, 37, 70), (2, 1, 3, 20, 70), 3),
]


def _small_values(shape, dtype, seed):
    """Small integers in ``dtype``: every sum of a few of them is exact, whatever the order."""
    generator = torch.Generator().manual_seed(seed)
    low = 0 if dtype in (ttnn.uint32, ttnn.uint16, ttnn.uint8) else -2
    values = torch.randint(low, 3, shape, generator=generator)
    if dtype in (ttnn.bfloat16, ttnn.float32):
        return values.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    return values.to(torch.int32)


def _repeating_index(input_shape, index_shape, dim, seed):
    return torch.randint(0, input_shape[dim], index_shape, generator=torch.Generator().manual_seed(seed))


def _docstring_nan_and_signed_zero_rule(op):
    """The (dtype, layout) pairs that the op's docstring says must not hold NaN and whose -0.0 can come out as 0.0, in
    a sentence like "``BFLOAT16`` input and source values in TILE layout must not be NaN, and ``-0.0`` can come out
    as ``0.0``"."""
    pairs = re.findall(
        r"``(\w+)`` input(?: and source)? values in (\w+) layout must not be NaN, and ``-0\.0`` can come out as ``0\.0``",
        op.__doc__,
    )
    return {(getattr(ttnn.DataType, dtype), getattr(ttnn.Layout, layout)) for dtype, layout in pairs}


def _with_negative_zeros(values, dtype):
    """Float values with every zero made -0.0, so a sum that keeps a -0.0 is checked too."""
    if dtype in (ttnn.bfloat16, ttnn.float32):
        values = torch.where(values == 0, torch.tensor(-0.0, dtype=values.dtype), values)
    return values


def _to_device(torch_tensor, dtype, layout, device, memory_config=None):
    return ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _expected(input_tensor, dim, index, source):
    return ttnn.to_torch(input_tensor).double().scatter_add(dim, index, ttnn.to_torch(source).double())


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.scatter_add))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.scatter_add, _INPUT_TABLE))
def test_scatter_add_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every input and source dtype and layout and every interleaved buffer type the ttnn.scatter_add docstring
    lists, over ranks 1 to 5, along the last dim and outer ones, with indices that repeat along dim."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.scatter_add)
    for case, (input_shape, index_shape, dim) in enumerate(_CASES):
        index = _repeating_index(input_shape, index_shape, dim, seed=case)
        input_tensor = _to_device(
            _with_negative_zeros(_small_values(input_shape, dtype, seed=case), dtype),
            dtype,
            layout,
            device,
            memory_config,
        )
        source = _to_device(
            _with_negative_zeros(_small_values(index_shape, dtype, seed=case + 100), dtype),
            dtype,
            layout,
            device,
            memory_config,
        )
        index_tensor = _to_device(index.to(torch.int32), ttnn.uint32, layout, device, memory_config)

        output = ttnn.scatter_add(input_tensor, dim, index_tensor, source, memory_config=memory_config)

        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config().buffer_type == buffer_type
        assert_exact(_expected(input_tensor, dim, index, source), ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("index_dtype, index_layout", docstring_dtype_layout_params(ttnn.scatter_add, _INDEX_TABLE))
def test_scatter_add_docstring_supported_index_inputs(index_dtype, index_layout, device):
    """Runs every index dtype and layout the ttnn.scatter_add docstring lists, with a BFLOAT16 input and source in both
    layouts, in L1 and with the default memory_config, which uses the input's."""
    check_readable(index_dtype, index_layout)
    input_shape, index_shape, dim = (2, 37, 70), (2, 37, 50), -1
    index = _repeating_index(input_shape, index_shape, dim, seed=0)
    for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        input_tensor = _to_device(
            _small_values(input_shape, ttnn.bfloat16, seed=0), ttnn.bfloat16, layout, device, ttnn.L1_MEMORY_CONFIG
        )
        source = _to_device(
            _small_values(index_shape, ttnn.bfloat16, seed=1), ttnn.bfloat16, layout, device, ttnn.L1_MEMORY_CONFIG
        )
        index_tensor = _to_device(index.to(torch.int32), index_dtype, index_layout, device)

        output = ttnn.scatter_add(input_tensor, dim, index_tensor, source)

        assert output.memory_config() == input_tensor.memory_config()
        assert_exact(_expected(input_tensor, dim, index, source), ttnn.to_torch(output))
