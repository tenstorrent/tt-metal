# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import inspect
import warnings

import pytest
import torch
import torch.nn.functional as F

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose
from loguru import logger


from tests.ttnn.unit_tests.operations.test_utils import TILE_HEIGHT, TILE_WIDTH, to_ttnn, to_torch

# Module-scoped device: opens once per file instead of once per test case.
pytestmark = pytest.mark.use_module_device


def torch_group_norm(input, num_groups, gamma=None, beta=None, eps=1e-05, compute_mean_rstd=True):
    N, _, _, _ = input.shape

    output = F.group_norm(input, num_groups, gamma, beta, eps)

    mean = rstd = None
    if compute_mean_rstd:
        x_view = input.view(N, num_groups, -1)
        mean = x_view.mean(dim=-1, keepdim=True)
        var = ((x_view - mean) ** 2).mean(dim=-1, keepdim=False)
        rstd = (var + eps).rsqrt()
        mean = mean.view(N, num_groups)
        rstd = rstd.view(N, num_groups)

    return output, mean, rstd


def torch_group_norm_backward(
    input,
    output_grad,
    num_groups,
    input_requires_grad,
    gamma_requires_grad,
    beta_requires_grad,
    gamma=None,
    beta=None,
    eps=1e-05,
):
    if not input_requires_grad and not gamma_requires_grad and not beta_requires_grad:
        return None, None, None

    input.requires_grad_(input_requires_grad)
    if gamma is not None:
        gamma.requires_grad_(gamma_requires_grad)
    if beta is not None:
        beta.requires_grad_(beta_requires_grad)

    output = F.group_norm(input, num_groups, gamma, beta, eps)
    output.backward(output_grad)

    gamma_grad = beta_grad = None
    if gamma is not None:
        gamma_grad = gamma.grad
    if beta is not None:
        beta_grad = beta.grad

    return input.grad, gamma_grad, beta_grad


def tt_group_norm(input, num_groups, gamma=None, beta=None, eps=1e-05, compute_mean_rstd=True, device=None):
    N, C, _, _ = input.shape

    gamma_beta_shape = [1, 1, 1, C]
    mean_rstd_shape = [1, 1, N, num_groups]

    npu_input = to_ttnn(input, device=device)
    npu_gamma = to_ttnn(gamma, device=device, shape=gamma_beta_shape)
    npu_beta = to_ttnn(beta, device=device, shape=gamma_beta_shape)

    npu_mean = npu_rstd = None
    if compute_mean_rstd:
        npu_mean = torch.empty(mean_rstd_shape, dtype=torch.bfloat16)
        npu_mean = to_ttnn(npu_mean, device=device)
        npu_rstd = torch.empty(mean_rstd_shape, dtype=torch.bfloat16)
        npu_rstd = to_ttnn(npu_rstd, device=device)

    # Forward
    npu_output, npu_mean, npu_rstd = ttnn.operations.moreh.group_norm(
        npu_input,
        num_groups,
        eps,
        npu_gamma,
        npu_beta,
        are_required_outputs=(True, compute_mean_rstd, compute_mean_rstd),
        mean=npu_mean,
        rstd=npu_rstd,
    )

    tt_output = to_torch(npu_output, shape=input.shape)

    tt_mean = tt_rstd = None
    if compute_mean_rstd:
        tt_mean = to_torch(npu_mean, shape=mean_rstd_shape).view(N, num_groups)
        tt_rstd = to_torch(npu_rstd, shape=mean_rstd_shape).view(N, num_groups)

    return tt_output, tt_mean, tt_rstd


def tt_group_norm_backward(
    input,
    output_grad,
    num_groups,
    input_requires_grad,
    gamma_requires_grad,
    beta_requires_grad,
    gamma=None,
    eps=1e-05,
    device=None,
):
    N, C, _, _ = input.shape

    gamma_beta_shape = [1, 1, 1, C]
    mean_rstd_shape = [1, 1, N, num_groups]

    x_view = input.view(N, num_groups, -1)
    mean = x_view.mean(dim=-1, keepdim=True)
    var = ((x_view - mean) ** 2).mean(dim=-1, keepdim=False)
    rstd = (var + eps).rsqrt()

    npu_output_grad = to_ttnn(output_grad, device=device)
    npu_input = to_ttnn(input, device=device)
    npu_mean = to_ttnn(mean, device=device, shape=mean_rstd_shape)
    npu_rstd = to_ttnn(rstd, device=device, shape=mean_rstd_shape)
    npu_gamma = to_ttnn(gamma, device=device, shape=gamma_beta_shape)

    npu_dx = None
    if input_requires_grad:
        npu_dx = torch.empty(input.shape, dtype=torch.bfloat16)
        npu_dx = to_ttnn(npu_dx, device=device)

    npu_dg = None
    if gamma_requires_grad:
        npu_dg = torch.empty(gamma_beta_shape, dtype=torch.bfloat16)
        npu_dg = to_ttnn(npu_dg, device=device)

    npu_db = None
    if beta_requires_grad:
        npu_db = torch.empty(gamma_beta_shape, dtype=torch.bfloat16)
        npu_db = to_ttnn(npu_db, device=device)

    # Backward
    npu_dx, npu_dg, npu_db = ttnn.operations.moreh.group_norm_backward(
        npu_output_grad,
        npu_input,
        npu_mean,
        npu_rstd,
        num_groups,
        are_required_outputs=(input_requires_grad, gamma_requires_grad, beta_requires_grad),
        gamma=npu_gamma,
        input_grad=npu_dx,
        gamma_grad=npu_dg,
        beta_grad=npu_db,
    )

    tt_input_grad = to_torch(npu_dx, shape=input.shape)

    tt_gamma_grad = tt_beta_grad = None
    if npu_dg is not None:
        tt_gamma_grad = to_torch(npu_dg, shape=gamma_beta_shape).view(C)
    if npu_db is not None:
        tt_beta_grad = to_torch(npu_db, shape=gamma_beta_shape).view(C)

    return tt_input_grad, tt_gamma_grad, tt_beta_grad


def make_input_tensors(input_shape, affine, do_backward=False):
    N, C, H, W = input_shape

    # output_grad_shape
    output_grad_shape = (N, C, H, W)
    # gamma_beta_shape
    gamma_beta_shape = [C]

    # cpu_dtype
    cpu_dtype = torch.float32

    # input
    input = torch.empty(input_shape, dtype=cpu_dtype).uniform_(-2, 2)

    # gamma
    gamma = None
    if affine:
        gamma = torch.empty(gamma_beta_shape, dtype=cpu_dtype).uniform_(-2, 2)

    # beta
    beta = None
    if affine:
        beta = torch.empty(gamma_beta_shape, dtype=cpu_dtype).uniform_(-2, 2)

    # output_grad
    output_grad = None
    if do_backward:
        output_grad = torch.empty(output_grad_shape, dtype=cpu_dtype).uniform_(-2, 2)

    return input, gamma, beta, output_grad


def run_test_moreh_group_norm(N, C_num_groups, HW, eps, affine, compute_mean_rstd, device):
    pytest.skip("Skipping test_moreh_group_norm for now - libstdc++ issue")

    H, W = HW
    C, num_groups = C_num_groups
    input_shape = (N, C, H, W)
    cpu_input, cpu_beta, cpu_gamma, _ = make_input_tensors(input_shape, affine)

    # expected
    expected_output, expected_mean, expected_rstd = torch_group_norm(
        cpu_input, num_groups, cpu_gamma, cpu_beta, eps, compute_mean_rstd
    )
    # actual
    actual_output, actual_mean, actual_rstd = tt_group_norm(
        cpu_input, num_groups, cpu_gamma, cpu_beta, eps, compute_mean_rstd, device
    )

    # Set rtol and atol
    rtol = atol = 0.1
    if (C_num_groups == [4, 1]) and (H == 512) and (W == 512) and affine:
        rtol = atol = 0.13

    # Check output
    pass_output, out_output = comp_allclose(expected_output, actual_output, rtol=rtol, atol=atol)
    logger.debug(f"output's {out_output}")
    assert pass_output

    # Check mean
    if compute_mean_rstd:
        pass_mean, out_mean = comp_allclose(expected_mean, actual_mean, rtol=rtol, atol=atol)
        logger.debug(f"mean's {out_mean}")
        assert pass_mean
    else:
        assert actual_mean is None

    # Check rstd
    if compute_mean_rstd:
        pass_rstd, out_rstd = comp_allclose(expected_rstd, actual_rstd, rtol=rtol, atol=atol)
        logger.debug(f"rstd's {out_rstd}")
        assert pass_rstd
    else:
        assert actual_rstd is None


@pytest.mark.parametrize(
    "N",
    [
        2,
    ],
)
@pytest.mark.parametrize(
    "C_num_groups",
    [
        [4, 1],
        [4, 2],
        [4, 4],
    ],
)
@pytest.mark.parametrize(
    "HW",
    [[23, 23], [512, 512]],
)
@pytest.mark.parametrize(
    "eps",
    [
        1e-05,
    ],
)
@pytest.mark.parametrize(
    "affine",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "compute_mean_rstd",
    [
        True,
        False,
    ],
)
def test_moreh_group_norm(N, C_num_groups, HW, eps, affine, compute_mean_rstd, device):
    torch.manual_seed(2024)

    run_test_moreh_group_norm(N, C_num_groups, HW, eps, affine, compute_mean_rstd, device)


@pytest.mark.parametrize(
    "N",
    [
        2,
    ],
)
@pytest.mark.parametrize(
    "C_num_groups",
    [
        [4, 1],
    ],
)
@pytest.mark.parametrize(
    "HW",
    [
        [23, 23],
    ],
)
@pytest.mark.parametrize(
    "eps",
    [
        1e-05,
    ],
)
@pytest.mark.parametrize(
    "affine",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "compute_mean_rstd",
    [
        True,
    ],
)
def test_moreh_group_norm_callback(N, C_num_groups, HW, eps, affine, compute_mean_rstd, device):
    torch.manual_seed(2024)
    # Start from an empty cache: the module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    num_program_cache_entries_list = []
    for i in range(2):
        run_test_moreh_group_norm(N, C_num_groups, HW, eps, affine, compute_mean_rstd, device)
        torch_dummy = torch.randn([32, 32])
        tt_dummy = to_ttnn(torch_dummy, device=device)
        num_program_cache_entries_list.append(device.num_program_cache_entries())
    logger.info(f"num_program_cache_entries_list={num_program_cache_entries_list}")
    assert num_program_cache_entries_list[0] > 0
    assert num_program_cache_entries_list[0] == num_program_cache_entries_list[1]


@pytest.mark.parametrize(
    "N, C_num_groups, HW",
    [
        [2, [8, 4], [32, 32]],
        [1, [32, 8], [64, 64]],
    ],
)
@pytest.mark.parametrize(
    "memory_configs",
    [
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG],
        [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
    ],
    ids=[
        "out_dram_mean_l1_rstd_l1",
        "out_l1_mean_dram_rstd_dram",
        "out_dram_mean_l1_rstd_dram",
        "out_l1_mean_l1_rstd_dram",
    ],
)
def test_moreh_group_norm_mean_rstd_memory_config(N, C_num_groups, HW, memory_configs, device):
    torch.manual_seed(2024)
    C, num_groups = C_num_groups
    H, W = HW
    memory_config, mean_memory_config, rstd_memory_config = memory_configs

    cpu_input = torch.randn(N, C, H, W, dtype=torch.bfloat16).float()
    _, expected_mean, expected_rstd = torch_group_norm(cpu_input, num_groups)

    npu_output, npu_mean, npu_rstd = ttnn.operations.moreh.group_norm(
        to_ttnn(cpu_input, device=device),
        num_groups,
        1e-05,
        are_required_outputs=(True, True, True),
        memory_config=memory_config,
        mean_memory_config=mean_memory_config,
        rstd_memory_config=rstd_memory_config,
    )

    assert npu_output.memory_config().buffer_type == memory_config.buffer_type
    assert npu_mean.memory_config().buffer_type == mean_memory_config.buffer_type
    assert npu_rstd.memory_config().buffer_type == rstd_memory_config.buffer_type

    actual_mean = to_torch(npu_mean).reshape(-1)[: N * num_groups].view(N, num_groups)
    actual_rstd = to_torch(npu_rstd).reshape(-1)[: N * num_groups].view(N, num_groups)
    rtol = atol = 0.1
    pass_mean, out_mean = comp_allclose(expected_mean, actual_mean, rtol=rtol, atol=atol)
    logger.debug(f"mean: {out_mean}")
    assert pass_mean
    pass_rstd, out_rstd = comp_allclose(expected_rstd, actual_rstd, rtol=rtol, atol=atol)
    logger.debug(f"rstd: {out_rstd}")
    assert pass_rstd


def run_test_moreh_group_norm_backward(
    N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
):
    H, W = HW
    if not affine and (gamma_requires_grad or beta_requires_grad):
        pytest.skip("gamma_requires_grad and beta_requires_grad are only valid when affine is True.")

    if not (input_requires_grad or gamma_requires_grad or beta_requires_grad):
        pytest.skip("at least one requires_grad should be True.")

    C, num_groups = C_num_groups
    input_shape = (N, C, H, W)
    cpu_input, cpu_gamma, cpu_beta, cpu_output_grad = make_input_tensors(input_shape, affine, do_backward=True)

    # expected
    expected_input_grad, expected_gamma_grad, expected_beta_grad = torch_group_norm_backward(
        cpu_input,
        cpu_output_grad,
        num_groups,
        input_requires_grad,
        gamma_requires_grad,
        beta_requires_grad,
        cpu_gamma,
        cpu_beta,
        eps,
    )
    # actual
    actual_input_grad, actual_gamma_grad, actual_beta_grad = tt_group_norm_backward(
        cpu_input,
        cpu_output_grad,
        num_groups,
        input_requires_grad,
        gamma_requires_grad,
        beta_requires_grad,
        cpu_gamma,
        eps,
        device,
    )

    # Set rtol and atol
    rtol = atol = 0.1

    # Check input_grad
    if expected_input_grad is not None:
        pass_input_grad, out_input_grad = comp_allclose(expected_input_grad, actual_input_grad, rtol=rtol, atol=atol)
        logger.debug(f"input_grad's {out_input_grad}")
        assert pass_input_grad
    else:
        assert actual_input_grad is None

    # I divide gamma_grad and beta_grad by (N * C * Ht * Wt), because the error of bf16 sum increases.
    Ht = (H + TILE_HEIGHT - 1) // TILE_HEIGHT
    Wt = (W + TILE_WIDTH - 1) // TILE_WIDTH
    divisor = N * C * Ht * Wt

    # Check gamma_grad
    if expected_gamma_grad is not None:
        pass_gamma_grad, out_gamma_grad = comp_allclose(
            expected_gamma_grad / divisor, actual_gamma_grad / divisor, rtol=rtol, atol=atol
        )
        logger.debug(f"gamma_grad's {out_gamma_grad}")
        assert pass_gamma_grad
    else:
        assert actual_gamma_grad is None

    # Check beta_grad
    if expected_beta_grad is not None:
        pass_beta_grad, out_beta_grad = comp_allclose(
            expected_beta_grad / divisor, actual_beta_grad / divisor, rtol=rtol, atol=atol
        )
        logger.debug(f"beta_grad's {out_beta_grad}")
        assert pass_beta_grad
    else:
        assert actual_beta_grad is None


@pytest.mark.parametrize(
    "N",
    [
        2,
    ],
)
@pytest.mark.parametrize(
    "C_num_groups",
    [
        [4, 1],
        [4, 2],
        [4, 4],
    ],
)
@pytest.mark.parametrize(
    "HW",
    [[23, 23], [512, 512]],
)
@pytest.mark.parametrize(
    "eps",
    [
        1e-05,
    ],
)
@pytest.mark.parametrize(
    "affine",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "input_requires_grad",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "gamma_requires_grad",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "beta_requires_grad",
    [
        True,
        False,
    ],
)
def test_moreh_group_norm_backward(
    N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
):
    torch.manual_seed(2024)
    run_test_moreh_group_norm_backward(
        N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
    )


@pytest.mark.parametrize(
    "N",
    [
        2,
    ],
)
@pytest.mark.parametrize(
    "C_num_groups",
    [
        [4, 1],
    ],
)
@pytest.mark.parametrize(
    "HW",
    [
        [23, 23],
    ],
)
@pytest.mark.parametrize(
    "eps",
    [
        1e-05,
    ],
)
@pytest.mark.parametrize(
    "affine",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "input_requires_grad",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "gamma_requires_grad",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "beta_requires_grad",
    [
        True,
    ],
)
def test_moreh_group_norm_backward_callback(
    N,
    C_num_groups,
    HW,
    eps,
    affine,
    input_requires_grad,
    gamma_requires_grad,
    beta_requires_grad,
    device,
):
    torch.manual_seed(2024)
    # Start from an empty cache: the module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    num_program_cache_entries_list = []
    for i in range(2):
        run_test_moreh_group_norm_backward(
            N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
        )
        torch_dummy = torch.randn([32, 32])
        tt_dummy = to_ttnn(torch_dummy, device=device)
        num_program_cache_entries_list.append(device.num_program_cache_entries())
    logger.info(f"num_program_cache_entries_list={num_program_cache_entries_list}")
    assert num_program_cache_entries_list[0] > 0
    assert num_program_cache_entries_list[0] == num_program_cache_entries_list[1]


@pytest.mark.parametrize(
    "are_required_outputs",
    [
        (True, False, False),
        (False, True, False),
    ],
    ids=["input_grad", "gamma_grad"],
)
def test_moreh_group_norm_backward_rejects_invalid_mean_volume(are_required_outputs, device, expect_error):
    torch.manual_seed(2024)

    N, C, H, W = 2, 4, 23, 23
    num_groups = 2
    input_shape = (N, C, H, W)
    mean_rstd_shape = [1, 1, N, num_groups]
    wrong_mean_shape = [1, 1, N + 1, num_groups]
    gamma_beta_shape = [1, 1, 1, C]

    cpu_input, _, _, cpu_output_grad = make_input_tensors(input_shape, affine=False, do_backward=True)

    x_view = cpu_input.view(N, num_groups, -1)
    cpu_rstd = (((x_view - x_view.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1, keepdim=False) + 1e-5).rsqrt()

    npu_output_grad = to_ttnn(cpu_output_grad, device=device)
    npu_input = to_ttnn(cpu_input, device=device)
    npu_mean = to_ttnn(torch.zeros(wrong_mean_shape, dtype=torch.bfloat16), device=device)
    npu_rstd = to_ttnn(cpu_rstd, device=device, shape=mean_rstd_shape)

    npu_input_grad = None
    if are_required_outputs[0]:
        npu_input_grad = to_ttnn(torch.empty(input_shape, dtype=torch.bfloat16), device=device)

    npu_gamma_grad = None
    if are_required_outputs[1]:
        npu_gamma_grad = to_ttnn(torch.empty(gamma_beta_shape, dtype=torch.bfloat16), device=device)

    with expect_error(RuntimeError, "mean must have logical volume"):
        ttnn.operations.moreh.group_norm_backward(
            npu_output_grad,
            npu_input,
            npu_mean,
            npu_rstd,
            num_groups,
            are_required_outputs=are_required_outputs,
            gamma=None,
            input_grad=npu_input_grad,
            gamma_grad=npu_gamma_grad,
            beta_grad=None,
        )


# Companion to test_moreh_layer_norm_backward_large_algorithm. This op already reaches the large
# input_grad algorithm through the [512, 512] parametrization above, but never with a mask buffer bound,
# because that shape is tile-aligned. Keeping the same tile count and only breaking the alignment
# (500 instead of 512) reaches the one remaining uncovered combination: large algorithm with mask_h_w
# live. num_inner_tiles = (C/num_groups) * Ht * Wt = 4 * 16 * 16 = 1024, well past the L1 budget.
@pytest.mark.parametrize("N", [2])
@pytest.mark.parametrize("C_num_groups", [[4, 1]])
@pytest.mark.parametrize("HW", [[500, 500]])
@pytest.mark.parametrize("eps", [1e-05])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("input_requires_grad", [True])
@pytest.mark.parametrize("gamma_requires_grad", [False, True])
@pytest.mark.parametrize("beta_requires_grad", [False])
def test_moreh_group_norm_backward_large_algorithm(
    N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
):
    torch.manual_seed(2024)
    run_test_moreh_group_norm_backward(
        N, C_num_groups, HW, eps, affine, input_requires_grad, gamma_requires_grad, beta_requires_grad, device
    )


# Regression test for the gamma_grad reader's wrong group index (#51278 item 5, fixed by the
# core-local -> global channel index rework). The plain parametrized suite above never catches it
# because uniform_(-2, 2) data gives near-identical per-group mean/rstd, so reading the wrong
# group's statistics still lands close to the reference. Scaling one group's channels by 100 pulls
# the per-group mean/rstd far apart, which makes the wrong-index path produce a gamma_grad that is
# wrong by orders of magnitude. G=2 with C=4 also covers the exact shape reported in the issue.
def run_test_moreh_group_norm_backward_gamma_grad_group_index(N, C_num_groups, HW, device):
    H, W = HW
    C, num_groups = C_num_groups
    input_shape = (N, C, H, W)

    torch.manual_seed(20240510)
    cpu_input, cpu_gamma, _, cpu_output_grad = make_input_tensors(input_shape, affine=True, do_backward=True)
    # Pull per-group statistics apart: scale the second group's channels by 100.
    cpu_input[:, C // num_groups :] *= 100.0

    expected_input_grad, expected_gamma_grad, expected_beta_grad = torch_group_norm_backward(
        cpu_input,
        cpu_output_grad,
        num_groups,
        input_requires_grad=False,
        gamma_requires_grad=True,
        beta_requires_grad=False,
        gamma=cpu_gamma,
        eps=1e-05,
    )
    actual_input_grad, actual_gamma_grad, actual_beta_grad = tt_group_norm_backward(
        cpu_input,
        cpu_output_grad,
        num_groups,
        input_requires_grad=False,
        gamma_requires_grad=True,
        beta_requires_grad=False,
        gamma=cpu_gamma,
        eps=1e-05,
        device=device,
    )

    assert actual_input_grad is None and actual_beta_grad is None

    # gamma_grad sums over N*H*W per channel; compare with a tolerance that scales with the
    # magnitudes involved (bf16 accumulation over the 100x-scaled group).
    Ht = (H + TILE_HEIGHT - 1) // TILE_HEIGHT
    Wt = (W + TILE_WIDTH - 1) // TILE_WIDTH
    divisor = N * C * Ht * Wt
    rtol = atol = 0.1
    pass_gamma_grad, out_gamma_grad = comp_allclose(
        expected_gamma_grad / divisor, actual_gamma_grad / divisor, rtol=rtol, atol=atol
    )
    logger.debug(f"gamma_grad's {out_gamma_grad}")
    assert pass_gamma_grad


@pytest.mark.parametrize("N", [1, 2])
@pytest.mark.parametrize("C_num_groups", [[4, 2], [8, 4]])
@pytest.mark.parametrize("HW", [[32, 32], [23, 23]])
def test_moreh_group_norm_backward_gamma_grad_group_index(N, C_num_groups, HW, device):
    run_test_moreh_group_norm_backward_gamma_grad_group_index(N, C_num_groups, HW, device)


@pytest.mark.parametrize("affine_width", [32, 256], ids=["narrower", "wider"])
@pytest.mark.parametrize("affine", ["gamma", "beta"])
def test_moreh_group_norm_rejects_mismatched_gamma_beta(device, affine_width, affine, expect_error):
    N, C, H, W, num_groups = 2, 128, 32, 32, 4
    good = to_ttnn(torch.rand([1, 1, 1, C]), device=device)
    bad = to_ttnn(torch.rand([1, 1, 1, affine_width]), device=device)
    with expect_error(RuntimeError, f"{affine} shape"):
        ttnn.operations.moreh.group_norm(
            to_ttnn(torch.rand([N, C, H, W]), device=device),
            num_groups,
            1e-5,
            bad if affine == "gamma" else good,
            bad if affine == "beta" else good,
            are_required_outputs=(True, False, False),
        )


@pytest.mark.parametrize("fast_runtime_mode", [True, False])
def test_moreh_group_norm_deprecation_warning_points_at_caller(fast_runtime_mode, device):
    tt_input = to_ttnn(torch.rand([1, 32, 32, 32]), device=device)
    with ttnn.manage_config("enable_fast_runtime_mode", fast_runtime_mode):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1
            ttnn.operations.moreh.group_norm(tt_input, 1, are_required_outputs=(True, False, False))
    deprecations = [w for w in record if issubclass(w.category, FutureWarning) and "moreh_group_norm" in str(w.message)]
    assert [(w.filename, w.lineno) for w in deprecations] == [(__file__, call_line)]


@pytest.mark.parametrize("are_required_outputs", [(True,), (True, True)], ids=["one", "two"])
def test_moreh_group_norm_rejects_short_required_outputs(device, are_required_outputs, expect_error):
    with expect_error(RuntimeError, "are_required_outputs must have 3 entries"):
        ttnn.operations.moreh.group_norm(
            to_ttnn(torch.rand([1, 32, 32, 32]), device=device), 1, are_required_outputs=are_required_outputs
        )


@pytest.mark.parametrize("are_required_outputs", [(True,), (True, True)], ids=["one", "two"])
def test_moreh_group_norm_backward_rejects_short_required_outputs(device, are_required_outputs, expect_error):
    N, C, num_groups = 1, 32, 1
    tensor = to_ttnn(torch.rand([N, C, 32, 32]), device=device)
    mean_rstd = to_ttnn(torch.rand([1, 1, N, num_groups]), device=device)
    with expect_error(RuntimeError, "are_required_outputs must have 3 entries"):
        ttnn.operations.moreh.group_norm_backward(
            tensor, tensor, mean_rstd, mean_rstd, num_groups, are_required_outputs=are_required_outputs
        )
