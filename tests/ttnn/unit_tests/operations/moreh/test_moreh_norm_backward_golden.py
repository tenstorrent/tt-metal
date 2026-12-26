# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


def _reference_grad(input_tensor, output_grad, dim, keepdim, p=2.0):
    x = input_tensor.clone().requires_grad_(True)
    forward = torch.linalg.vector_norm(x, ord=p, dim=dim, keepdim=keepdim)
    return torch.autograd.grad(forward, (x,), output_grad.reshape(forward.shape))[0]


@pytest.mark.parametrize(
    "dim, keepdim, grad_shape",
    [
        (3, False, (2, 3, 4, 1)),
        ([1, 3], False, (2, 4, 1)),
        (3, True, (2, 3, 4, 1)),
        (1, False, (2, 4, 5)),
    ],
)
def test_moreh_norm_backward_golden_accepts_moreh_grad_shape(dim, keepdim, grad_shape):
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 3, 4, 5)
    output_grad = torch.randn(grad_shape)

    output = ttnn.get_golden_function(ttnn.moreh_norm_backward)(
        input_tensor, None, output_grad, 2.0, dim=dim, keepdim=keepdim
    )

    expected = _reference_grad(input_tensor, output_grad, dim, keepdim)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
