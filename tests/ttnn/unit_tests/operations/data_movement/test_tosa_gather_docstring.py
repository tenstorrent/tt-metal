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
from tt_py_test_utils_common.utility_functions import is_quasar

# The ttnn.tosa_gather docstring says the op is not supported on Quasar.
pytestmark = pytest.mark.skipif(
    is_quasar() and "Not supported on Quasar" in ttnn.tosa_gather.__doc__,
    reason="ttnn.tosa_gather doesn't run on Quasar",
)

_INPUT_TABLE = "Supported dtypes and layouts for input tensor values"
_INDEX_TABLE = "Supported dtypes and layouts for index tensor values"

# (N, K, C, W): sizes that are not multiples of 32, more indices than rows, and more than 256 rows.
_SHAPES = [(2, 37, 50, 19), (3, 8, 1, 21), (1, 300, 70, 129)]


def _index(N, K, W, seed):
    return torch.randint(0, K, (N, W), generator=torch.Generator().manual_seed(seed))


def _docstring_nan_and_signed_zero_rule(op):
    """The (dtype, layout) pairs that the op's docstring says must not hold NaN and whose -0.0 can come out as 0.0, in
    a sentence like "``BFLOAT16`` input values in TILE layout must not be NaN, and ``-0.0`` can come out as ``0.0``"."""
    pairs = re.findall(
        r"``(\w+)`` input(?: and source)? values in (\w+) layout must not be NaN, and ``-0\.0`` can come out as ``0\.0``",
        op.__doc__,
    )
    return {(getattr(ttnn.DataType, dtype), getattr(ttnn.Layout, layout)) for dtype, layout in pairs}


def _expected(input_tensor, index):
    values = ttnn.to_torch(input_tensor).double()
    return torch.gather(values, 1, index.unsqueeze(-1).expand(-1, -1, values.shape[-1]))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.tosa_gather))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tosa_gather, _INPUT_TABLE))
def test_tosa_gather_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every input dtype and layout and every interleaved buffer type the ttnn.tosa_gather docstring lists, with a
    UINT32 index in the input's layout and memory configuration and the input's memory_config, with values over each
    dtype's whole range, leaving out NaN and comparing zeros without their sign where the docstring says so."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    exact = (dtype, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_gather)
    for case, (N, K, C, W) in enumerate(_SHAPES):
        index = _index(N, K, W, seed=case)
        input_tensor = ttnn.from_torch(
            full_range_input((N, K, C), dtype, seed=case, nan=exact),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        index_tensor = ttnn.from_torch(
            index.to(torch.int32), dtype=ttnn.uint32, layout=layout, device=device, memory_config=memory_config
        )

        output = ttnn.tosa_gather(input_tensor, index_tensor, memory_config=memory_config)

        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config() == memory_config
        assert_exact(_expected(input_tensor, index), ttnn.to_torch(output), signed_zeros=exact)


@pytest.mark.parametrize("index_dtype, layout", docstring_dtype_layout_params(ttnn.tosa_gather, _INDEX_TABLE))
def test_tosa_gather_docstring_supported_index_inputs(index_dtype, layout, device):
    """Runs every index dtype and layout the ttnn.tosa_gather docstring lists, with a BFLOAT16 input in the same layout
    and memory configuration, in L1, and with the default memory_config, which keeps the input's."""
    check_readable(index_dtype, layout)
    exact = (ttnn.bfloat16, layout) not in _docstring_nan_and_signed_zero_rule(ttnn.tosa_gather)
    N, K, C, W = _SHAPES[0]
    index = _index(N, K, W, seed=0)
    input_tensor = ttnn.from_torch(
        full_range_input((N, K, C), ttnn.bfloat16, nan=exact),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    index_tensor = ttnn.from_torch(
        index.to(torch.int32), dtype=index_dtype, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )

    output = ttnn.tosa_gather(input_tensor, index_tensor)

    assert output.memory_config() == input_tensor.memory_config()
    assert_exact(_expected(input_tensor, index), ttnn.to_torch(output), signed_zeros=exact)
