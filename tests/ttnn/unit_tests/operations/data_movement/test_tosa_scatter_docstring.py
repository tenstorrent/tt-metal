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
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input

_INPUT_TABLE = "Supported dtypes and layouts for input and source tensor values"
_INDEX_TABLE = "Supported dtypes and layouts for index tensor values"

# (N, K, C, W): sizes that are not multiples of 32, a single channel, and more than 256 rows and written rows.
_SHAPES = [(2, 37, 50, 19), (3, 8, 1, 5), (1, 300, 70, 129)]


def _index(N, K, W, seed):
    """Output rows for the W source rows of each batch, each in [0, K) and at most once per batch."""
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(K, generator=generator)[:W] for _ in range(N)])


def _docstring_nan_and_signed_zero_rule(op):
    """The (dtype, layout) pairs that the op's docstring says must not hold NaN and whose -0.0 can come out as 0.0, in
    a sentence like "``BFLOAT16`` input and source values in TILE layout must not be NaN, and ``-0.0`` can come out
    as ``0.0``"."""
    pairs = re.findall(
        r"``(\w+)`` input(?: and source)? values in (\w+) layout must not be NaN, and ``-0\.0`` can come out as ``0\.0``",
        op.__doc__,
    )
    return {(getattr(ttnn.DataType, dtype), getattr(ttnn.Layout, layout)) for dtype, layout in pairs}


def _expected(input_tensor, index, source):
    expected = ttnn.to_torch(input_tensor).double()
    rows = ttnn.to_torch(source).double()
    for n in range(expected.shape[0]):
        expected[n, index[n]] = rows[n]
    return expected


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.tosa_scatter))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tosa_scatter, _INPUT_TABLE))
def test_tosa_scatter_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every input and source dtype and layout and every interleaved buffer type the ttnn.tosa_scatter docstring
    lists, with a UINT32 index, with values over each dtype's whole range, leaving out NaN and comparing zeros without
    their sign where the docstring says so."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_scatter)
    for case, (N, K, C, W) in enumerate(_SHAPES):
        index = _index(N, K, W, seed=case)
        input_tensor = ttnn.from_torch(
            full_range_input((N, K, C), dtype, seed=case, nan=exact),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        source = ttnn.from_torch(
            full_range_input((N, W, C), dtype, seed=case + 100, nan=exact),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        index_tensor = ttnn.from_torch(
            index.to(torch.int32), dtype=ttnn.uint32, layout=layout, device=device, memory_config=memory_config
        )

        output = ttnn.tosa_scatter(input_tensor, index_tensor, source, memory_config=memory_config)

        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config().buffer_type == buffer_type
        assert_exact(_expected(input_tensor, index, source), ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("index_dtype, index_layout", docstring_dtype_layout_params(ttnn.tosa_scatter, _INDEX_TABLE))
def test_tosa_scatter_docstring_supported_index_inputs(index_dtype, index_layout, device):
    """Runs every index dtype and layout the ttnn.tosa_scatter docstring lists, with a BFLOAT16 input and source in
    both layouts, in L1 and with the default memory_config, which uses the input's."""
    check_readable(index_dtype, index_layout)
    N, K, C, W = _SHAPES[0]
    index = _index(N, K, W, seed=0)
    for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        exact = (ttnn.bfloat16, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_scatter)
        input_tensor = ttnn.from_torch(
            full_range_input((N, K, C), ttnn.bfloat16, nan=exact),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        source = ttnn.from_torch(
            full_range_input((N, W, C), ttnn.bfloat16, seed=1, nan=exact),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        index_tensor = ttnn.from_torch(index.to(torch.int32), dtype=index_dtype, layout=index_layout, device=device)

        output = ttnn.tosa_scatter(input_tensor, index_tensor, source)

        assert output.memory_config() == input_tensor.memory_config()
        assert_exact(_expected(input_tensor, index, source), ttnn.to_torch(output), signed_zeros=exact)
