# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose
from tests.ttnn.unit_tests.operations.test_utils import (
    TILE_HEIGHT,
    TILE_WIDTH,
    check_dim,
    compute_kernel_ids,
    compute_kernel_options,
    create_ttnn_tilized_tensor,
    get_compute_kernel_options,
)

# Module-scoped device: opens once per file instead of once per test case.
pytestmark = pytest.mark.use_module_device


def run_moreh_mean(
    input_shape_dim,
    device,
    *,
    keepdim=False,
    compute_kernel_options=None,
    optional_output=False,
    torch_dtype=torch.float32,
    ttnn_dtype=ttnn.bfloat16,
):
    # TODO @mrshaw01: Support bfloat8_b in kernel
    if ttnn_dtype == ttnn.bfloat8_b:
        pytest.skip(f"bfloat8_b is not supported in the kernel")

    input_shape, dim = input_shape_dim
    check_dim(input_shape, dim, keepdim)

    # run torch
    torch_input = torch.rand(input_shape, dtype=torch_dtype)
    torch_output = torch.mean(torch_input, dim=dim, keepdim=keepdim)

    # run ttnn
    ttnn_input = create_ttnn_tilized_tensor(torch_input, device, ttnn_dtype)
    ttnn_output = (
        create_ttnn_tilized_tensor(torch.empty_like(torch_output), device, ttnn_dtype) if optional_output else None
    )
    ttnn_output = ttnn.operations.moreh.mean(
        ttnn_input,
        dim=dim,
        keepdim=keepdim,
        output=ttnn_output,
        compute_kernel_config=get_compute_kernel_options(compute_kernel_options),
    )
    output = ttnn.to_torch(ttnn_output)

    rtol = atol = 0.1
    passing, out = comp_allclose(torch_output, output, rtol=rtol, atol=atol)
    logger.info(f"passing={passing}")
    logger.info(f"out={out}")
    assert passing


def run_moreh_mean_backward(
    input_shape_dim,
    device,
    *,
    keepdim=False,
    compute_kernel_options=None,
    create_input_grad=False,
    torch_dtype=torch.float32,
    ttnn_dtype=ttnn.bfloat16,
):
    # TODO @mrshaw01: Support bfloat8_b in kernel
    if ttnn_dtype == ttnn.bfloat8_b:
        pytest.skip(f"bfloat8_b is not supported in the kernel")

    input_shape, dim = input_shape_dim
    check_dim(input_shape, dim, keepdim)

    # run torch
    torch_input = torch.rand(input_shape, dtype=torch_dtype)
    torch_input.requires_grad_()
    torch_output = torch.mean(torch_input, dim=dim, keepdim=keepdim)
    torch_output_grad = torch.rand(torch_output.shape, dtype=torch_dtype)
    torch_output.backward(torch_output_grad)

    # run ttnn
    ttnn_output_grad = create_ttnn_tilized_tensor(torch_output_grad, device, ttnn_dtype)
    if create_input_grad:
        input_grad_shape = tuple(torch_input.shape)
        ttnn_input_grad = ttnn.operations.moreh.mean_backward(
            ttnn_output_grad,
            dim=dim,
            keepdim=keepdim,
            input_grad_shape=input_grad_shape,
            compute_kernel_config=get_compute_kernel_options(compute_kernel_options),
        )
    else:
        ttnn_input_grad = create_ttnn_tilized_tensor(torch.empty_like(torch_input), device, ttnn_dtype)
        ttnn.operations.moreh.mean_backward(
            ttnn_output_grad,
            dim=dim,
            keepdim=keepdim,
            input_grad=ttnn_input_grad,
            compute_kernel_config=get_compute_kernel_options(compute_kernel_options),
        )
    input_grad = ttnn.to_torch(ttnn_input_grad)

    rtol = atol = 0.1
    passing, output_pcc = comp_allclose(torch_input.grad, input_grad, rtol=rtol, atol=atol)
    logger.info(f"Out passing={passing}")
    logger.info(f"Output pcc={output_pcc}")
    assert passing


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw single tile
        [[TILE_HEIGHT - 15, TILE_WIDTH - 10], [0]],  # h
        [[TILE_HEIGHT - 15, TILE_WIDTH - 10], [1]],  # w
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd single tile
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [0]],  # n
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [1]],  # c
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [2]],  # d
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0]],  # n
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [2]],  # d
        # multiple dims
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0, 1, 2]],
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1, 2]],
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0, 2, 4]],
        # all dims
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], None],
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_moreh_mean_ttnn_dtype(input_shape_dim, keepdim, ttnn_dtype, device):
    torch.manual_seed(2024)
    run_moreh_mean(input_shape_dim, device, keepdim=keepdim, ttnn_dtype=ttnn_dtype)


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
    ],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_moreh_mean_compute_kernel_options(input_shape_dim, compute_kernel_options, device):
    torch.manual_seed(2024)
    run_moreh_mean(input_shape_dim, device, keepdim=True, compute_kernel_options=compute_kernel_options)


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
    ],
)
@pytest.mark.parametrize("optional_output", [True, False])
def test_moreh_mean_optional_output(input_shape_dim, optional_output, device):
    torch.manual_seed(2024)
    run_moreh_mean(input_shape_dim, device, keepdim=True, optional_output=optional_output)


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
    ],
)
def test_moreh_mean_callback(input_shape_dim, device):
    torch.manual_seed(2024)
    # Start from an empty cache: the module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    num_program_cache_entries_list = []
    for i in range(2):
        run_moreh_mean(input_shape_dim, device, keepdim=True)
        torch_dummy = torch.randn([32, 32])
        ttnn_dummy = ttnn.from_torch(torch_dummy, device=device)
        num_program_cache_entries_list.append(device.num_program_cache_entries())
    logger.info(f"num_program_cache_entries_list={num_program_cache_entries_list}")
    assert num_program_cache_entries_list[0] > 0
    assert num_program_cache_entries_list[0] == num_program_cache_entries_list[1]


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw single tile
        [[TILE_HEIGHT - 15, TILE_WIDTH - 10], [1]],  # h
        [[TILE_HEIGHT - 15, TILE_WIDTH - 10], [1]],  # w
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # # ncd single tile
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [0]],  # n
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [1]],  # c
        [[3, 4, 5, TILE_HEIGHT - 15, TILE_WIDTH - 10], [2]],  # d
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0]],  # n
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [2]],  # d
        # multiple dims
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0, 1, 2]],
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1, 2]],
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0, 2, 4]],
        # all dims
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], None],
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_moreh_mean_backward_ttnn_dtype(ttnn_dtype, input_shape_dim, keepdim, device):
    torch.manual_seed(2024)
    run_moreh_mean_backward(input_shape_dim, device, keepdim=keepdim, ttnn_dtype=ttnn_dtype)


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
    ],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_moreh_mean_backward_compute_kernel_options(input_shape_dim, compute_kernel_options, device):
    torch.manual_seed(2024)
    run_moreh_mean_backward(input_shape_dim, device, keepdim=True, compute_kernel_options=compute_kernel_options)


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [0]],  # h
        [[TILE_HEIGHT * 4, TILE_WIDTH * 5], [1]],  # w
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [1]],  # c
    ],
)
def test_moreh_mean_backward_callback(input_shape_dim, device):
    torch.manual_seed(2024)
    # Start from an empty cache: the module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    num_program_cache_entries_list = []
    for i in range(2):
        run_moreh_mean_backward(input_shape_dim, device, keepdim=True)
        torch_dummy = torch.randn([32, 32])
        ttnn_dummy = ttnn.from_torch(torch_dummy, device=device)
        num_program_cache_entries_list.append(device.num_program_cache_entries())
    logger.info(f"num_program_cache_entries_list={num_program_cache_entries_list}")
    assert num_program_cache_entries_list[0] > 0
    assert num_program_cache_entries_list[0] == num_program_cache_entries_list[1]


@pytest.mark.parametrize(
    "input_shape_dim",
    [
        # hw multiple tiles
        [[TILE_HEIGHT * 4 - 10, TILE_WIDTH * 5 - 20], [0]],  # h
        [[TILE_HEIGHT * 4 - 10, TILE_WIDTH * 5 - 20], [1]],  # h
        # ncd multiple tile
        [[3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10], [0, 2]],  # c
        # rank-1
        [[5], [0]],
        [[5], None],
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("create_input_grad", [True, False])
def test_moreh_mean_backward_create_input_grad(input_shape_dim, keepdim, create_input_grad, device):
    torch.manual_seed(2024)
    run_moreh_mean_backward(input_shape_dim, device, keepdim=keepdim, create_input_grad=create_input_grad)


@pytest.mark.parametrize(
    "input_shape",
    [
        [3, 4, 5, TILE_HEIGHT * 3 - 15, TILE_WIDTH * 4 - 10],
        [4, 5, TILE_HEIGHT * 2 - 7, TILE_WIDTH * 3 - 3],
    ],
)
@pytest.mark.parametrize("create_input_grad", [True, False])
def test_moreh_mean_backward_all_dims_no_keepdim(input_shape, create_input_grad, device):
    torch.manual_seed(2024)
    torch_input = torch.rand(input_shape, dtype=torch.float32, requires_grad=True)
    torch_output = torch.mean(torch_input)
    torch_output_grad = torch.rand([], dtype=torch.float32)
    torch_output.backward(torch_output_grad)

    ttnn_output_grad = create_ttnn_tilized_tensor(torch_output_grad.reshape(1, 1), device, ttnn.bfloat16)
    if create_input_grad:
        ttnn_input_grad = ttnn.operations.moreh.mean_backward(
            ttnn_output_grad, dim=None, keepdim=False, input_grad_shape=tuple(input_shape)
        )
    else:
        ttnn_input_grad = create_ttnn_tilized_tensor(torch.empty(input_shape), device, ttnn.bfloat16)
        ttnn.operations.moreh.mean_backward(ttnn_output_grad, dim=None, keepdim=False, input_grad=ttnn_input_grad)
    input_grad = ttnn.to_torch(ttnn_input_grad).float()

    # The expected gradient is ~1e-6 per element, so compare relatively: a scaler built from the
    # output_grad rank is off by orders of magnitude yet still inside an absolute tolerance.
    assert torch.allclose(torch_input.grad, input_grad, rtol=0.02, atol=0.0)


@pytest.mark.parametrize(
    "input_shape, dim",
    [
        ([1, 1, TILE_HEIGHT, TILE_WIDTH], 3),
        ([2, 3, TILE_HEIGHT * 2, TILE_WIDTH * 2], 2),
        ([2, 3, TILE_HEIGHT * 2, TILE_WIDTH * 2], 3),
        ([2, 3, TILE_HEIGHT * 2, TILE_WIDTH * 2], [2, 3]),
        ([1, 1, TILE_HEIGHT * 2, 100], 3),
        ([45, 22], 1),
        ([3, 4, 5, 17, 22], 3),
        ([3, 4, 5, 17, 22], [3, 4]),
    ],
)
@pytest.mark.parametrize("output_grad_keepdim_shape", [False, True], ids=["squeezed", "keepdim_shaped"])
@pytest.mark.parametrize("create_input_grad", [True, False])
def test_moreh_mean_backward_keepdim_false_last_dims(
    input_shape, dim, output_grad_keepdim_shape, create_input_grad, device
):
    """keepdim=False over one of the last two dims, with output_grad shaped as torch gives it (the reduced dims
    dropped) and as the forward op returns it (the reduced dims kept as 1)."""
    torch.manual_seed(2024)
    torch_input = torch.rand(input_shape, requires_grad=True)
    torch_output = torch.mean(torch_input, dim=dim, keepdim=False)
    torch_output_grad = torch.rand(torch_output.shape).bfloat16().float()
    torch_output.backward(torch_output_grad)
    expected = torch_input.grad

    output_grad = torch_output_grad
    if output_grad_keepdim_shape:
        output_grad = output_grad.reshape(torch.mean(torch_input, dim=dim, keepdim=True).shape)
    ttnn_output_grad = create_ttnn_tilized_tensor(output_grad, device, ttnn.bfloat16)
    if create_input_grad:
        ttnn_input_grad = ttnn.operations.moreh.mean_backward(
            ttnn_output_grad, dim=dim, keepdim=False, input_grad_shape=tuple(input_shape)
        )
    else:
        ttnn_input_grad = create_ttnn_tilized_tensor(torch.empty(input_shape), device, ttnn.bfloat16)
        ttnn.operations.moreh.mean_backward(ttnn_output_grad, dim=dim, keepdim=False, input_grad=ttnn_input_grad)
    actual = ttnn.to_torch(ttnn_input_grad).float()

    assert actual.shape == expected.shape
    tolerance = 0.02 * expected.abs().max() + 0.02 * expected.abs()
    assert ((actual - expected).abs() <= tolerance).all()


@pytest.mark.parametrize(
    "input_shape, dim",
    [([1, 2048, 32, 32], 1), ([1, 1, 32, 32 * 512], 3)],
    ids=["nc", "w"],
)
def test_moreh_mean_fp32_dest_acc_keeps_running_sum_precision(device, input_shape, dim):
    """With fp32_dest_acc_en the running sum over a long reduced dim stays in fp32: a bf16 sum stops absorbing
    values in [1, 2) once it reaches 256, and a sum reloaded through Tf32 SrcA loses about 2^-11 per reload."""
    torch.manual_seed(0)
    torch_input = torch.rand(input_shape).add_(1.0).bfloat16()
    expected = torch_input.to(torch.float64).mean(dim=dim, keepdim=True)
    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def max_error(fp32_dest_acc_en):
        config = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en
        )
        output = ttnn.operations.moreh.mean(ttnn_input, dim=dim, keepdim=True, compute_kernel_config=config)
        return (ttnn.to_torch(output).to(torch.float64) - expected).abs().max().item()

    fp32_error, default_error = max_error(True), max_error(False)
    logger.info(f"max error: fp32_dest_acc_en={fp32_error:.3e}, off={default_error:.3e}")
    assert fp32_error <= 2**-8  # half a bf16 step in [1, 2): only the output is rounded
    assert fp32_error < default_error / 10
