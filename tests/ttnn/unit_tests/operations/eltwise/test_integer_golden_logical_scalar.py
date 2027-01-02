# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

OPS = [("logical_and", torch.logical_and), ("logical_or", torch.logical_or), ("logical_xor", torch.logical_xor)]


@pytest.mark.parametrize("op_name, torch_op", OPS)
@pytest.mark.parametrize(
    "dtype, scalar, expected",
    [
        (torch.uint16, 0, False),
        (torch.uint16, 1, True),
        (torch.uint16, 65535, True),
        (torch.uint16, 65536, False),
        (torch.uint16, -65536, False),
        (torch.uint16, 65537, True),
        (torch.uint32, 0, False),
        (torch.uint32, 4294967295, True),
    ],
)
def test_logical_unsigned_scalar_operand(op_name, torch_op, dtype, scalar, expected):
    x = torch.tensor([0, 1, 0, 2, 65535], dtype=torch.int64).to(dtype)
    want = torch_op(x != 0, torch.tensor(expected, dtype=torch.bool))
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    assert torch.equal(golden(x, scalar), want)
