# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "dtype, values",
    [
        (torch.uint16, [0, 1, 0x7FFF, 0x8000, 0xFFFF]),
        (torch.uint32, [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]),
    ],
    ids=["uint16", "uint32"],
)
def test_abs_unsigned(dtype, values):
    x = torch.tensor(values, dtype=torch.int64).to(dtype)
    expected = x.clone()
    importlib.import_module("ttnn.operations.unary")
    result = ttnn.get_golden_function(ttnn.abs)(x)
    assert result.dtype == dtype
    assert torch.equal(result, expected)
    assert torch.equal(x, expected)
    assert result.data_ptr() != x.data_ptr()


@pytest.mark.parametrize(
    "dtype, values",
    [
        (torch.int32, [-7, -1, 0, 1, 2147483647]),
        (torch.float32, [-2.5, -0.0, 0.0, 1.5]),
    ],
    ids=["int32", "float32"],
)
def test_abs_signed_and_float_match_torch(dtype, values):
    x = torch.tensor(values, dtype=dtype)
    result = ttnn.get_golden_function(ttnn.abs)(x)
    assert result.dtype == dtype
    assert torch.equal(result, torch.abs(x))
