# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import (
    data_gen_pt_tt,
    data_gen_pt_tt_prod,
    compare_results,
)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),  # 0
        (torch.Size([1, 1, 320, 384])),  # 1
        (torch.Size([4, 2, 32, 32])),  # 2
        (torch.Size([1, 3, 320, 384])),  # 3
        (torch.Size([4, 3, 32, 32])),  # 4
        (torch.Size([4, 3, 64, 64])),  # 5
        (torch.Size([4, 3, 320, 320])),  # 6
        (torch.Size([4, 3, 32, 32])),  # 7
        (torch.Size([1, 3, 320, 320])),  # 8
        (torch.Size([1, 4, 320, 384])),  # 9
        (torch.Size([4, 4, 32, 32])),  # 10
        (torch.Size([5, 4, 32, 32])),  # 11
        (torch.Size([6, 4, 32, 32])),  # 12
        (torch.Size([4, 5, 32, 32])),  # 13
        (torch.Size([4, 6, 32, 32])),  # 14
        (torch.Size([4, 10, 32, 32])),  # 15
        (torch.Size([4, 20, 32, 32])),  # 16
        (torch.Size([4, 30, 32, 32])),  # 17
        (torch.Size([4, 31, 32, 32])),  # 18
        (torch.Size([4, 32, 32, 32])),  # 19
        (torch.Size([4, 33, 32, 32])),  # 20
        (torch.Size([4, 63, 32, 32])),  # 21
        (torch.Size([4, 64, 32, 32])),  # 22
        (torch.Size([32, 64, 64, 64])),  # 23
    ),
)
@pytest.mark.parametrize(
    "dim",
    [-4, -3, -2, -1, 0, 1, 2, 3, None],
)
def test_bw_prod(input_shapes, dim, device):
    all_dimensions = dim is None
    in_data, input_tensor = data_gen_pt_tt(input_shapes, device, True)
    grad_data, grad_tensor = data_gen_pt_tt_prod(input_shapes, device, all_dimensions, dim)

    if all_dimensions:
        pyt_y = torch.prod(in_data)
        tt_output_tensor_on_device = ttnn.prod_bw(grad_tensor, input_tensor)
    else:
        pyt_y = torch.prod(in_data, dim=dim, keepdim=True)
        tt_output_tensor_on_device = ttnn.prod_bw(grad_tensor, input_tensor, dim=dim)

    in_data.retain_grad()
    pyt_y.backward(gradient=grad_data)

    golden_tensor = [in_data.grad]

    comp_pass = compare_results(tt_output_tensor_on_device, golden_tensor)

    assert comp_pass


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([32, 64, 64, 64])),
    ),
)
def test_bw_prod_default_both(input_shapes, device):
    in_data, input_tensor = data_gen_pt_tt(input_shapes, device, True)
    grad_data, grad_tensor = data_gen_pt_tt_prod(input_shapes, device)
    pyt_y = torch.prod(in_data)
    tt_output_tensor_on_device = ttnn.prod_bw(grad_tensor, input_tensor)
    in_data.retain_grad()
    pyt_y.backward(gradient=grad_data)

    golden_tensor = [in_data.grad]

    comp_pass = compare_results(tt_output_tensor_on_device, golden_tensor)

    assert comp_pass


@pytest.mark.parametrize(
    "input_shapes",
    (
        torch.Size([2, 3, 50, 100]),
        torch.Size([1, 1, 32, 100]),
    ),
)
@pytest.mark.parametrize(
    "dim, keepdim_grad",
    [
        (0, True),
        (1, True),
        (2, False),
        (2, True),
        (3, False),
        (3, True),
        (-1, False),
        (-1, True),
        (-2, False),
        (-2, True),
        (-3, True),
        (-4, True),
    ],
)
def test_bw_prod_non_tile_aligned(input_shapes, dim, keepdim_grad, device):
    torch.manual_seed(0)
    in_data = (0.75 + 0.5 * torch.rand(input_shapes, dtype=torch.bfloat16)).requires_grad_(True)
    grad_shape = list(input_shapes)
    grad_shape[dim] = 1
    grad_data = torch.randn(grad_shape, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(in_data.detach(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    if keepdim_grad:
        grad_tensor = ttnn.from_torch(grad_data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    else:
        grad_full = torch.zeros(input_shapes, dtype=torch.bfloat16)
        if dim in (3, -1):
            grad_full[:, :, :, :1] = grad_data
        else:
            grad_full[:, :, :1, :] = grad_data
        grad_tensor = ttnn.from_torch(grad_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    pyt_y = torch.prod(in_data, dim=dim, keepdim=True)
    in_data.retain_grad()
    pyt_y.backward(gradient=grad_data)

    tt_output_tensor_on_device = ttnn.prod_bw(grad_tensor, input_tensor, dim=dim)
    tt_output = ttnn.to_torch(tt_output_tensor_on_device[0])

    assert tt_output.shape == input_shapes
    # Use 0.99 PCC (matching compare_results) due to bf16 rounding over products of up to 100 terms divided by x_i.
    assert_with_pcc(in_data.grad, tt_output, 0.99)
