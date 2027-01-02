# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

# A float pad value that an integer dtype can't hold is truncated toward zero and saturated, and NaN gives 0, so the
# padding is the same on every host.
PAD_CASES = [
    (ttnn.uint32, -1.0, 0),
    (ttnn.uint32, 5.0e9, 4294967295),
    (ttnn.int32, float("nan"), 0),
    (ttnn.int32, 3.0e9, 2147483647),
    (ttnn.int32, -3.0e9, -2147483648),
    (ttnn.int32, 2.9, 2),
    (ttnn.uint16, -1.0, 0),
    (ttnn.uint8, 300.0, 255),
]


def _padding_values(tensor):
    return set(tensor.to_torch_with_padded_shape()[..., 30:, :].flatten().tolist())


@pytest.mark.parametrize("dtype, pad_value, expected", PAD_CASES)
def test_host_pad_integer_pad_value(dtype, pad_value, expected):
    data = torch.arange(30 * 30, dtype=torch.int32).reshape(1, 1, 30, 30)
    tensor = ttnn.from_torch(data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    padded = tensor.pad([1, 1, 32, 32], [0, 0, 0, 0], pad_value)
    assert _padding_values(padded) == {expected}


@pytest.mark.parametrize(
    "pad_value, expected",
    [(float("nan"), 0), (3.0e9, 2147483647), (-3.0e9, -2147483648), (2.9, 2)],
)
def test_from_torch_int32_pad_value(pad_value, expected):
    data = torch.arange(30 * 30, dtype=torch.int32).reshape(1, 1, 30, 30)
    tensor = ttnn.from_torch(data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, pad_value=pad_value)
    assert _padding_values(tensor) == {expected}
