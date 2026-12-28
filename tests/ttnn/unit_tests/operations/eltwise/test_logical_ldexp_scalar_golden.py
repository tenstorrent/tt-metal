# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("name", ["logical_and", "logical_or", "logical_xor", "ldexp"])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rhs", [-2, 0, 0.5, torch.tensor([0.5, 1.0, -1.0])])
def test_logical_ldexp_scalar_golden(name, inplace, dtype, rhs):
    a = torch.tensor([[-1.0, 0.0, 2.0]], dtype=dtype)
    b = rhs if isinstance(rhs, torch.Tensor) else torch.full_like(a, rhs)
    expected = getattr(torch, name)(a, b)
    op = getattr(ttnn, name + ("_" if inplace else ""))
    if inplace and name.startswith("logical"):
        expected = expected.to(dtype)
    actual = ttnn.get_golden_function(op)(a, rhs)
    torch.testing.assert_close(actual, expected)
