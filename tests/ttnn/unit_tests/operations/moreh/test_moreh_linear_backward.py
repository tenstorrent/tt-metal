# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc
from tests.ttnn.nightly.unit_tests.operations.moreh.test_moreh_linear import moreh_linear_backward
from tests.ttnn.unit_tests.operations.test_utils import create_ttnn_tilized_tensor, get_compute_kernel_options, to_ttnn

pytestmark = pytest.mark.use_module_device


def run_moreh_linear_backward_bias_only_test(output_shape, bias_shape, device):
    # Not the nightly helper: its zero padding hides a broken mask, and it can't request bias_grad alone.
    torch_input = torch.randint(-2, 3, output_shape[:-1] + [64], dtype=torch.float32)
    torch_weight = torch.randint(-2, 3, [output_shape[-1], 64], dtype=torch.float32)
    torch_bias = torch.randint(-10, 10, bias_shape, dtype=torch.float32).requires_grad_()
    torch_output_grad = torch.randint(-2, 3, output_shape, dtype=torch.float32)
    torch.nn.functional.linear(torch_input, torch_weight, torch_bias).backward(torch_output_grad)

    tt_bias_grad = to_ttnn(torch.full(bias_shape, float("nan")), device=device)
    # The check reads this buffer, not the return value.
    ttnn.moreh_linear_backward(
        create_ttnn_tilized_tensor(torch_output_grad, device, ttnn.bfloat16),
        to_ttnn(torch_input, device=device),
        to_ttnn(torch_weight, device=device),
        are_required_outputs=[False, False, True],
        bias=to_ttnn(torch_bias.detach(), device=device),
        bias_grad=tt_bias_grad,
        compute_kernel_config=get_compute_kernel_options(False),
    )

    actual_bias_grad = ttnn.to_torch(tt_bias_grad).reshape(bias_shape)
    passing, output_pcc = comp_allclose_and_pcc(torch_bias.grad, actual_bias_grad, pcc=0.999, rtol=0.1, atol=0.1)
    assert passing, output_pcc


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "shapes, requires_input_grad, requires_weight_grad, requires_bias_grad, fp32_dest_acc_en",
    [
        # (input, weight, bias, output)
        (([32, 64], [96, 64], [1, 96], [32, 96]), True, True, True, False),
        (([32, 64], [96, 64], [1, 1], [32, 96]), True, True, True, False),
        (([2, 3, 32, 64], [96, 64], [1, 96], [2, 3, 32, 96]), True, True, True, False),
        (([32, 64], [96, 64], [1, 96], [32, 96]), True, False, False, False),
        (([32, 64], [96, 64], [1, 96], [32, 96]), True, True, True, True),
    ],
    ids=["bias_1d", "bias_scalar", "batched_weight_grad", "input_grad_only", "fp32_dest_acc"],
)
def test_moreh_linear_backward(
    shapes, requires_input_grad, requires_weight_grad, requires_bias_grad, fp32_dest_acc_en, device
):
    torch.manual_seed(0)
    assert moreh_linear_backward(
        shapes,
        requires_input_grad,
        requires_weight_grad,
        requires_bias_grad,
        get_compute_kernel_options(fp32_dest_acc_en),
        device,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "output_shape, bias_shape",
    [
        ([33, 50], [1, 1]),
        ([2, 33, 50], [1, 50]),
        ([32, 149 * 32], [1, 149 * 32]),
    ],
    ids=["single_core_unaligned", "multi_core_unaligned", "multi_core_group_2"],
)
def test_moreh_linear_backward_bias_only(output_shape, bias_shape, device):
    torch.manual_seed(0)
    run_moreh_linear_backward_bias_only_test(output_shape, bias_shape, device)


def test_moreh_linear_backward_rejects_mismatched_bias_grad(device, expect_error):
    # The bias-grad program sizes its buffers from output_grad, so an fp32 bias_grad would be written as bf16.
    tt = lambda t, d=ttnn.bfloat16: ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT, device=device)
    dy, x, w = tt(torch.randn(1, 1, 32, 64)), tt(torch.randn(1, 1, 32, 32)), tt(torch.randn(1, 1, 64, 32))
    b, db = tt(torch.randn(1, 1, 1, 64)), tt(torch.zeros(1, 1, 1, 64), ttnn.float32)
    with expect_error(RuntimeError, "must match the output_grad dtype"):
        ttnn.moreh_linear_backward(dy, x, w, are_required_outputs=[False, False, True], bias=b, bias_grad=db)


def test_moreh_linear_backward_rejects_bias_grad_width_mismatch(device, expect_error):
    # The bias-grad kernel writes one tile per output_grad width tile, so a narrower bias_grad
    # would be written past its end instead of being rejected.
    torch.manual_seed(0)
    tt = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_grad = tt(torch.randn(1, 1, 32, 64))
    input_tensor = tt(torch.randn(1, 1, 32, 32))
    weight = tt(torch.randn(1, 1, 64, 32))
    bias = tt(torch.randn(1, 1, 1, 64))
    bias_grad = tt(torch.zeros(1, 1, 1, 32))

    with expect_error(RuntimeError, "bias_grad last dimension"):
        ttnn.moreh_linear_backward(
            output_grad,
            input_tensor,
            weight,
            are_required_outputs=[False, False, True],
            bias=bias,
            bias_grad=bias_grad,
        )


def test_moreh_linear_backward_rejects_bias_grad_width_mismatch_without_bias(device, expect_error):
    # The bias-grad program never reads bias for sizing, so the width check must also run with bias=None.
    torch.manual_seed(0)
    tt = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_grad = tt(torch.randn(1, 1, 32, 64))
    input_tensor = tt(torch.randn(1, 1, 32, 32))
    weight = tt(torch.randn(1, 1, 64, 32))
    bias_grad = tt(torch.zeros(1, 1, 1, 32))

    with expect_error(RuntimeError, "bias_grad last dimension"):
        ttnn.moreh_linear_backward(
            output_grad,
            input_tensor,
            weight,
            are_required_outputs=[False, False, True],
            bias=None,
            bias_grad=bias_grad,
        )


@pytest.mark.parametrize("bias_width", [1, 48, 64], ids=["scalar", "mismatched-vector", "matching-vector"])
def test_moreh_linear_backward_allocates_bias_grad_from_bias(device, expect_error, bias_width):
    def to_device(tensor):
        return ttnn.from_torch(tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output_grad = to_device(torch.ones(1, 1, 32, 64))
    input_tensor = to_device(torch.zeros(1, 1, 32, 32))
    weight = to_device(torch.zeros(1, 1, 64, 32))
    bias = to_device(torch.zeros(1, 1, 1, bias_width))
    args = (output_grad, input_tensor, weight)
    kwargs = dict(are_required_outputs=[False, False, True], bias=bias)

    if bias_width == 48:
        with expect_error(RuntimeError, "bias last dimension"):
            ttnn.moreh_linear_backward(*args, **kwargs)
        return

    _, _, bias_grad = ttnn.moreh_linear_backward(*args, **kwargs)
    expected = torch.full((1, 1, 1, bias_width), 2048 if bias_width == 1 else 32, dtype=torch.bfloat16)
    torch.testing.assert_close(ttnn.to_torch(bias_grad), expected)
