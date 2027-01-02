# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("p", [0.0, 1.0, 2.0, 3.0, float("inf")], ids=["p0", "p1", "p2", "p3", "inf"])
@pytest.mark.parametrize("dim", [3, 2], ids=["w", "h"])
@pytest.mark.parametrize("keepdim", [True, False], ids=["keepdim", "squeeze"])
def test_moreh_norm_golden_accepts_int32_input(p, dim, keepdim):
    torch.manual_seed(0)
    # The device converts INT32 input to BFLOAT16 by value before the norm; values up to 64 are exact.
    input_tensor = torch.randint(-64, 65, (2, 3, 4, 5), dtype=torch.int32)

    golden = ttnn.get_golden_function(ttnn.moreh_norm)
    actual = golden(input_tensor, p, dim=dim, keepdim=keepdim)
    # moreh keeps a reduced tile dimension as size 1 even when keepdim is False.
    expected = torch.linalg.vector_norm(input_tensor.to(torch.bfloat16), ord=p, dim=dim, keepdim=True)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_moreh_norm_golden_float32_input_unchanged():
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 3, 4, 5, dtype=torch.float32)

    golden = ttnn.get_golden_function(ttnn.moreh_norm)
    actual = golden(input_tensor, 2.0, dim=3, keepdim=True)
    expected = torch.linalg.vector_norm(input_tensor, ord=2.0, dim=3, keepdim=True)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
