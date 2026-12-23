# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import random

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc
from loguru import logger
from tests.ttnn.utils_for_testing import assert_equal

from tests.tt_eager.python_api_testing.unit_testing.misc.test_utils import TILE_HEIGHT, TILE_WIDTH

# Module-scoped device: opens once per file instead of once per test case.
pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("num_iters_of_each_case", [2])
@pytest.mark.parametrize("range_of_padding", [(0, 21, 10)])  # [0, 10, 20]
@pytest.mark.parametrize("range_of_n", [(1, 4)])
@pytest.mark.parametrize("range_of_c", [(1, 4)])
@pytest.mark.parametrize("range_of_ht", [(1, 4)])
@pytest.mark.parametrize("range_of_wt", [(1, 4)])
@pytest.mark.parametrize("max_norm", [2.0, 1.0, -1.0])
@pytest.mark.parametrize("norm_type", [2.0, -0.8, 2.2])
@pytest.mark.parametrize("num_parameters", [32, 128])
def test_moreh_clip_grad_norm(
    num_iters_of_each_case,
    num_parameters,
    max_norm,
    norm_type,
    range_of_n,
    range_of_c,
    range_of_ht,
    range_of_wt,
    range_of_padding,
    device,
):
    torch.manual_seed(2023)
    random.seed(2023)

    cpu_dtype = torch.float32
    npu_dtype = ttnn.bfloat16

    cpu_inputs = []
    npu_inputs = []
    input_shapes = []

    for _ in range(num_iters_of_each_case):
        for _ in range(num_parameters):
            n = random.randint(*range_of_n)
            c = random.randint(*range_of_c)
            ht = random.randint(*range_of_ht)
            wt = random.randint(*range_of_wt)
            padding_h = random.randrange(*range_of_padding)
            padding_w = random.randrange(*range_of_padding)

            input_shape = (
                n,
                c,
                ht * TILE_HEIGHT - padding_h,
                wt * TILE_WIDTH - padding_w,
            )

            param = torch.nn.Parameter(torch.empty(input_shape, dtype=cpu_dtype))
            grad = torch.empty(input_shape, dtype=cpu_dtype).uniform_(0, 2.5)
            param.grad = grad

            cpu_inputs.append(param)
            npu_inputs.append(
                ttnn.from_torch(grad.clone().bfloat16(), dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device)
            )
            # npu_inputs.append(to_npu(grad.clone().bfloat16(), device, npu_dtype=npu_dtype))
            input_shapes.append(input_shape)

        cpu_total_norm = torch.nn.utils.clip_grad_norm_(cpu_inputs, max_norm, norm_type)
        npu_total_norm = ttnn.operations.moreh.clip_grad_norm(npu_inputs, max_norm, norm_type)
        actual_total_norm = ttnn.to_torch(npu_total_norm).reshape(1)
        expected_total_norm = cpu_total_norm

        rtol = atol = 0.1
        # Check total_norm
        pass_total_norm, out_total_norm = comp_allclose_and_pcc(
            actual_total_norm, expected_total_norm, rtol=rtol, atol=atol
        )
        logger.debug(f"total_norm's {out_total_norm}")
        assert pass_total_norm

        # Check inputs
        for i in range(num_parameters):
            expected_input_i = cpu_inputs[i].grad
            actual_input_i = ttnn.to_torch(npu_inputs[i])
            pass_input_i, out_input_i = comp_allclose_and_pcc(expected_input_i, actual_input_i, rtol=rtol, atol=atol)
            logger.debug(f"inputs[{i}]-shape[{input_shapes[i]}]'s {out_input_i}")
            assert pass_input_i


@pytest.mark.parametrize("norm_type", [float("inf"), float("-inf"), 0.0])
@pytest.mark.parametrize("max_norm", [1.0, 0.5])
@pytest.mark.parametrize(
    "input_shapes",
    [
        [(1, 1, TILE_HEIGHT, TILE_WIDTH)],
        [(2, 3, 2 * TILE_HEIGHT - 7, 3 * TILE_WIDTH - 5), (1, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1)],
        [(1, 2, TILE_HEIGHT + 3, TILE_WIDTH), (1, 1, TILE_HEIGHT, 2 * TILE_WIDTH - 9), (1, 1, 5, 7)],
    ],
)
def test_moreh_clip_grad_norm_special_norm_type(input_shapes, max_norm, norm_type, device):
    """norm_type in {inf, -inf, 0} does not go through Sum[|e|^p]^(1/p); the per-tensor norms
    (max, min, nonzero count) are combined with the same order, exactly as torch does."""
    torch.manual_seed(2023)

    cpu_dtype = torch.float32
    npu_dtype = ttnn.bfloat16

    cpu_inputs = []
    npu_inputs = []
    for input_shape in input_shapes:
        param = torch.nn.Parameter(torch.empty(input_shape, dtype=cpu_dtype))
        # Round-trip through bfloat16 so torch and ttnn see identical gradients: max / min are
        # order statistics, so a single rounding difference would change the result.
        grad = torch.empty(input_shape, dtype=cpu_dtype).uniform_(-2.5, 2.5).bfloat16().float()
        # Plant a few exact zeros so the -inf and 0 orders exercise their edge values.
        grad.flatten()[::97] = 0.0
        param.grad = grad
        cpu_inputs.append(param)
        npu_inputs.append(ttnn.from_torch(grad.bfloat16(), dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device))

    cpu_total_norm = torch.nn.utils.clip_grad_norm_(cpu_inputs, max_norm, norm_type)
    npu_total_norm = ttnn.operations.moreh.clip_grad_norm(npu_inputs, max_norm, norm_type)
    actual_total_norm = ttnn.to_torch(npu_total_norm).reshape(1)

    rtol = atol = 0.02
    pass_total_norm, out_total_norm = comp_allclose_and_pcc(
        actual_total_norm, cpu_total_norm.reshape(1), rtol=rtol, atol=atol
    )
    logger.debug(f"total_norm's {out_total_norm}")
    assert pass_total_norm

    for i, cpu_input in enumerate(cpu_inputs):
        expected_input_i = cpu_input.grad
        actual_input_i = ttnn.to_torch(npu_inputs[i])
        pass_input_i, out_input_i = comp_allclose_and_pcc(expected_input_i, actual_input_i, rtol=rtol, atol=atol)
        logger.debug(f"inputs[{i}]-shape[{input_shapes[i]}]'s {out_input_i}")
        assert pass_input_i


def test_moreh_clip_grad_norm_zero_order_counts_past_256(device):
    """norm_type=0 counts the gradients that have a nonzero element. The count must keep growing past 256,
    where a BFLOAT16 running count would round 257 back to 256."""
    torch.manual_seed(2023)

    num_parameters = 300
    max_norm = 1.0
    cpu_inputs = []
    npu_inputs = []
    for _ in range(num_parameters):
        grad = torch.empty((1, 1, TILE_HEIGHT, TILE_WIDTH)).uniform_(0.5, 1.5).bfloat16().float()
        param = torch.nn.Parameter(torch.empty_like(grad))
        param.grad = grad
        cpu_inputs.append(param)
        npu_inputs.append(ttnn.from_torch(grad.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))

    cpu_total_norm = torch.nn.utils.clip_grad_norm_(cpu_inputs, max_norm, 0.0)
    npu_total_norm = ttnn.operations.moreh.clip_grad_norm(npu_inputs, max_norm, 0.0)

    assert cpu_total_norm.item() == num_parameters
    assert ttnn.to_torch(npu_total_norm).reshape(1).item() == num_parameters

    rtol = atol = 0.02
    for i in (0, num_parameters - 1):
        pass_input_i, out_input_i = comp_allclose_and_pcc(
            cpu_inputs[i].grad, ttnn.to_torch(npu_inputs[i]), rtol=rtol, atol=atol
        )
        logger.debug(f"inputs[{i}]'s {out_input_i}")
        assert pass_input_i


@pytest.mark.parametrize("error_if_nonfinite", [True, False])
def test_moreh_clip_grad_norm_with_error_if_nonfinite(error_if_nonfinite, device, expect_error):
    torch.manual_seed(2023)

    cpu_dtype = torch.bfloat16
    npu_dtype = ttnn.bfloat16

    input_shape = [4, 4, 4 * TILE_HEIGHT, 4 * TILE_WIDTH]
    param = torch.nn.Parameter(torch.empty(input_shape, dtype=cpu_dtype))
    grad = torch.randn(input_shape, dtype=cpu_dtype)
    param.grad = grad

    max_norm = 1.0
    norm_type = float("nan")

    expected_error_msg = (
        f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot be clipped."
    )

    # Check vanilla torch behavior
    try:
        torch.nn.utils.clip_grad_norm_((param), max_norm, norm_type, error_if_nonfinite)
        assert not error_if_nonfinite
    except RuntimeError as actual_error_msg:
        assert expected_error_msg in str(actual_error_msg)
        assert error_if_nonfinite

    # Check tt behavior
    def run_clip_grad_norm():
        ttnn.operations.moreh.clip_grad_norm(
            [ttnn.from_torch(param.grad.bfloat16(), dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device)],
            max_norm,
            norm_type,
            error_if_nonfinite,
        )

    if error_if_nonfinite:
        with expect_error(RuntimeError, r"The total norm of order"):
            run_clip_grad_norm()
    else:
        run_clip_grad_norm()


@pytest.mark.parametrize(
    "input_shapes",
    [
        [[50]],
        [[32, 64]],
        [[2, 40, 50]],
        [[1, 1, 1, 40, 50]],
        [[2, 1, 3, 40, 50]],
        [[40, 50], [1, 1, 64, 32], [3, 70, 33]],
    ],
    ids=["rank1", "rank2", "rank3", "rank5", "rank5_batched", "mixed_ranks"],
)
@pytest.mark.parametrize("norm_type", [2.0, 1.0])
def test_moreh_clip_grad_norm_non_4d_inputs(input_shapes, norm_type, device):
    torch.manual_seed(2023)

    max_norm = 1.0
    cpu_inputs = []
    npu_inputs = []
    for input_shape in input_shapes:
        param = torch.nn.Parameter(torch.empty(input_shape, dtype=torch.float32))
        grad = torch.empty(input_shape, dtype=torch.float32).uniform_(0, 2.5).bfloat16()
        param.grad = grad.float()
        cpu_inputs.append(param)
        npu_inputs.append(ttnn.from_torch(grad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))

    expected_total_norm = torch.nn.utils.clip_grad_norm_(cpu_inputs, max_norm, norm_type)
    npu_total_norm = ttnn.operations.moreh.clip_grad_norm(npu_inputs, max_norm, norm_type)
    actual_total_norm = ttnn.to_torch(npu_total_norm).reshape(1)

    rtol = atol = 0.1
    pass_total_norm, out_total_norm = comp_allclose_and_pcc(
        actual_total_norm, expected_total_norm, rtol=rtol, atol=atol
    )
    logger.debug(f"total_norm's {out_total_norm}")
    assert pass_total_norm

    for i, input_shape in enumerate(input_shapes):
        actual_input_i = ttnn.to_torch(npu_inputs[i])
        assert list(actual_input_i.shape) == list(input_shape)
        pass_input_i, out_input_i = comp_allclose_and_pcc(cpu_inputs[i].grad, actual_input_i, rtol=rtol, atol=atol)
        logger.debug(f"inputs[{i}]-shape[{input_shape}]'s {out_input_i}")
        assert pass_input_i
