# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize(
    "dtype, bits, values",
    [
        (torch.uint16, 16, [0, 1, 2, 0x7FFF, 0x8000, 0xFFFF]),
        (torch.uint32, 32, [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xDEADBEEF]),
    ],
    ids=["uint16", "uint32"],
)
def test_bitwise_not_unsigned(dtype, bits, values):
    x = torch.tensor(values, dtype=torch.int64).to(dtype)
    expected = (torch.tensor(values, dtype=torch.int64) ^ ((1 << bits) - 1)).to(dtype)
    golden = ttnn.get_golden_function(ttnn.bitwise_not)
    result = golden(x)
    assert result.dtype == dtype
    assert torch.equal(result, expected)
