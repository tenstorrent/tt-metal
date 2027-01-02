# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

# Converting float data to an integer dtype on the host saturates out-of-range values and maps NaN to the type's
# maximum, as ttnn.typecast does on the device, so the result is the same on every host.
VALUES = [float("nan"), float("inf"), float("-inf"), 3.0e9, -3.0e9, -1.0, 2.5, 7.0]

EXPECTED = {
    ttnn.int32: [2147483647, 2147483647, -2147483648, 2147483647, -2147483648, -1, 2, 7],
    ttnn.uint32: [4294967295, 4294967295, 0, 3000000000, 0, 0, 2, 7],
    ttnn.uint16: [65535, 65535, 0, 65535, 0, 0, 2, 7],
    ttnn.uint8: [255, 255, 0, 255, 0, 0, 2, 7],
}


@pytest.mark.parametrize("dtype", list(EXPECTED))
def test_from_torch_float_to_integer_dtype(dtype):
    data = torch.tensor([VALUES * 4] * 32).reshape(1, 1, 32, 32)
    result = ttnn.to_torch(ttnn.from_torch(data, dtype=dtype)).to(torch.int64)
    assert result[0, 0, 0, :8].tolist() == EXPECTED[dtype]


@pytest.mark.parametrize("dtype", list(EXPECTED))
def test_to_dtype_float_to_integer_dtype(dtype):
    data = torch.tensor([VALUES * 4] * 32).reshape(1, 1, 32, 32)
    tensor = ttnn.from_torch(data, dtype=ttnn.float32)
    result = ttnn.to_torch(ttnn.to_dtype(tensor, dtype)).to(torch.int64)
    assert result[0, 0, 0, :8].tolist() == EXPECTED[dtype]


@pytest.mark.parametrize("dtype", list(EXPECTED))
def test_host_golden_matches_conversion(dtype):
    from ttnn.operations.golden_common import golden_host_float_to_integer

    data = torch.tensor(VALUES, dtype=torch.float32)
    assert golden_host_float_to_integer(data, dtype).to(torch.int64).tolist() == EXPECTED[dtype]
