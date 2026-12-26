# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("dim, grad_shape", [(3, (2, 3, 4, 1)), ([], (1, 1))], ids=["tile", "all"])
def test_moreh_sum_backward_golden_keepdim_false(dim, grad_shape):
    torch.manual_seed(0)
    input_shape = (2, 3, 4, 5)
    input_tensor = torch.randn(input_shape)
    output_grad = torch.randn(grad_shape)
    golden_function = ttnn.get_golden_function(ttnn.moreh_sum_backward)

    actual = golden_function(output_grad, input=input_tensor, dim=dim, keepdim=False)

    expected = torch.broadcast_to(output_grad, input_shape)
    assert torch.equal(actual, expected)


def test_moreh_sum_backward_golden_uses_input_grad_shape():
    torch.manual_seed(0)
    input_grad = torch.empty(2, 3, 4, 5)
    output_grad = torch.randn(2, 3, 4, 1)
    golden_function = ttnn.get_golden_function(ttnn.moreh_sum_backward)

    actual = golden_function(output_grad, input_grad=input_grad, dim=3, keepdim=False)

    expected = torch.broadcast_to(output_grad, input_grad.shape)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "dim, output_grad_shape, count",
    [
        (3, (2, 3, 4, 1), 5),
        ([1, 3], (2, 4, 1), 15),
        ([], (1, 1), 120),
    ],
    ids=["tile", "tile_and_batch", "all"],
)
def test_moreh_mean_backward_golden_keepdim_false(dim, output_grad_shape, count):
    torch.manual_seed(0)
    input_shape = (2, 3, 4, 5)
    output_grad = torch.randn(output_grad_shape)
    golden_function = ttnn.get_golden_function(ttnn.moreh_mean_backward)

    actual = golden_function(output_grad, dim=dim, keepdim=False, input_grad_shape=input_shape)

    reduced_dims = [dim] if isinstance(dim, int) else dim or range(len(input_shape))
    grad_shape = [1 if axis in reduced_dims else size for axis, size in enumerate(input_shape)]
    expected = torch.broadcast_to(output_grad.reshape(grad_shape), input_shape) / count
    assert torch.allclose(actual, expected)
