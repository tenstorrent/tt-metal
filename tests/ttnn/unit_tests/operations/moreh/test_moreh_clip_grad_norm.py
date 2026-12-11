# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import warnings

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc
from tests.ttnn.unit_tests.operations.test_utils import create_ttnn_tilized_tensor, get_compute_kernel_options

pytestmark = pytest.mark.use_module_device

# Tolerance for the fp32-accumulation tests below. The norm comes back in bf16, so its rounding alone is up to 2^-8
# relative. The 2e-3 on top covers the rest: step1 rounds each |x|^p to 19 bits on its way through the FPU, and the
# fp32 root costs a few fp32 ulps. On main the large-gradient cases read 40% low or worse, far outside this margin.
PRECISE_NORM_RTOL = 2e-3 + 2**-8

# Nightly has no clip_grad_norm helper (its logic is inline in test_* functions), so this file has its own.


def run_moreh_clip_grad_norm_test(
    input_shapes,
    norm_type,
    device,
    clip_ratio=0.5,
    error_if_nonfinite=False,
    provide_total_norm=False,
    fp32_dest_acc_en=False,
):
    torch_params = []
    tt_inputs = []
    for shape in input_shapes:
        param = torch.nn.Parameter(torch.empty(shape))
        param.grad = torch.empty(shape).uniform_(0, 2.5)
        torch_params.append(param)
        tt_inputs.append(create_ttnn_tilized_tensor(param.grad.bfloat16(), device, ttnn.bfloat16))

    # max_norm relative to the actual norm, so every norm_type clips by the same factor.
    norm = torch.linalg.vector_norm(torch.cat([param.grad.flatten() for param in torch_params]), ord=norm_type)
    max_norm = clip_ratio * norm.item()
    torch_total_norm = torch.nn.utils.clip_grad_norm_(
        torch_params, max_norm, norm_type, error_if_nonfinite=error_if_nonfinite
    )

    # NaN, so a total norm the op never writes fails.
    tt_total_norm = None
    if provide_total_norm:
        tt_total_norm = create_ttnn_tilized_tensor(torch.full([1, 1], float("nan")), device, ttnn.bfloat16)
    with pytest.warns(FutureWarning, match="moreh_clip_grad_norm"):
        result = ttnn.moreh_clip_grad_norm(
            tt_inputs,
            max_norm,
            norm_type,
            error_if_nonfinite=error_if_nonfinite,
            total_norm=tt_total_norm,
            compute_kernel_config=get_compute_kernel_options(fp32_dest_acc_en),
        )

    # Relative only: a negative norm_type gives a total norm around 1e-5.
    actual_total_norm = ttnn.to_torch(tt_total_norm if provide_total_norm else result).reshape(1).float()
    assert torch.allclose(actual_total_norm, torch_total_norm.reshape(1), rtol=0.1, atol=0), (
        actual_total_norm,
        torch_total_norm,
    )

    # step3 scales the inputs in place.
    for param, tt_input in zip(torch_params, tt_inputs):
        passing, output_pcc = comp_allclose_and_pcc(param.grad, ttnn.to_torch(tt_input), rtol=0.1, atol=0.1)
        assert passing, output_pcc


@pytest.mark.merge_gate
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
@pytest.mark.parametrize(
    "norm_type",
    [
        2.0,
        1.0,
        2.2,
        -0.8,
    ],
    ids=["p2", "p1", "p2_2", "p_negative"],
)
def test_moreh_clip_grad_norm(norm_type, fp32_dest_acc_en, device):
    torch.manual_seed(0)
    run_moreh_clip_grad_norm_test([[1, 1, 32, 32]] * 3, norm_type, device, fp32_dest_acc_en=fp32_dest_acc_en)


@pytest.mark.merge_gate
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
@pytest.mark.parametrize(
    "input_shapes, clip_ratio, error_if_nonfinite, provide_total_norm",
    [
        ([[1, 1, 30, 50], [2, 3, 40, 20], [1, 2, 64, 70]], 0.5, False, False),
        ([[1, 1, 32, 32]] * 149, 0.5, False, False),
        ([[1, 1, 32, 32]] * 3, 2.0, False, False),
        ([[1, 1, 32, 32]] * 3, 0.5, True, False),
        ([[1, 1, 32, 32]] * 3, 0.5, False, True),
    ],
    ids=["unaligned", "multi_round", "no_clipping", "error_if_nonfinite_finite_norm", "provided_total_norm"],
)
def test_moreh_clip_grad_norm_corner_cases(
    input_shapes, clip_ratio, error_if_nonfinite, provide_total_norm, fp32_dest_acc_en, device
):
    torch.manual_seed(0)
    run_moreh_clip_grad_norm_test(
        input_shapes,
        2.0,
        device,
        clip_ratio=clip_ratio,
        error_if_nonfinite=error_if_nonfinite,
        provide_total_norm=provide_total_norm,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


def check_norm_against_fp64(grads, norm_type, device):
    tt_grads = [create_ttnn_tilized_tensor(grad, device, ttnn.bfloat16) for grad in grads]
    expected = torch.linalg.vector_norm(torch.cat([grad.double().flatten() for grad in grads]), ord=norm_type)
    with pytest.warns(FutureWarning, match="moreh_clip_grad_norm"):
        actual = ttnn.to_torch(ttnn.moreh_clip_grad_norm(tt_grads, 1e9, norm_type)).reshape(1).double()
    assert torch.allclose(actual, expected.reshape(1), rtol=PRECISE_NORM_RTOL, atol=0), (actual, expected)


@pytest.mark.merge_gate
@pytest.mark.parametrize("norm_type", [2.0, 1.0], ids=["p2", "p1"])
def test_moreh_clip_grad_norm_large_gradient_precise(norm_type, device):
    # One gradient of 4,096 tiles: main reads 0.6x (p2) and 0.24x (p1) here.
    torch.manual_seed(0)
    grad = ((torch.rand(1, 1, 32 * 4096, 32) * 2 - 1) * 1e-3).bfloat16()
    check_norm_against_fp64([grad], norm_type, device)


@pytest.mark.merge_gate
@pytest.mark.parametrize("sizes", ["mixed", "equal"])
@pytest.mark.parametrize("norm_type", [2.0, 1.0], ids=["p2", "p1"])
def test_moreh_clip_grad_norm_many_gradients(sizes, norm_type, device):
    # 300 gradients, so step1 runs several launches and step2 adds 300 per-gradient sums.
    # mixed: 1 to 256 tiles, most of them unaligned, with scales from 1e-3 to 10, so the sums differ a lot.
    # equal: one tile each, so the sums are all about the same; a bf16 running sum in step2 drifts on these.
    torch.manual_seed(0)
    if sizes == "equal":
        grads = [torch.randn(1, 1, 32, 32).bfloat16() for _ in range(300)]
    else:
        grads = []
        for _ in range(300):
            ht, wt = torch.randint(1, 17, (2,)).tolist()
            pad_h, pad_w = torch.randint(0, 32, (2,)).tolist()
            scale = 10.0 ** torch.empty(1).uniform_(-3, 1).item()
            grads.append((torch.randn(1, 1, 32 * ht - pad_h, 32 * wt - pad_w) * scale).bfloat16())
    check_norm_against_fp64(grads, norm_type, device)


@pytest.mark.merge_gate
@pytest.mark.parametrize("bad_value", [float("inf"), float("nan")], ids=["inf", "nan"])
@pytest.mark.parametrize("norm_type", [2.0, 1.0], ids=["p2", "p1"])
def test_moreh_clip_grad_norm_nonfinite_gradient(bad_value, norm_type, device, expect_error):
    # One inf or NaN element makes the norm non-finite, so error_if_nonfinite raises.
    torch.manual_seed(0)
    grad = torch.rand(1, 1, 32, 32).bfloat16()
    grad[0, 0, 0, 0] = bad_value
    tt_grad = create_ttnn_tilized_tensor(grad, device, ttnn.bfloat16)
    with pytest.warns(FutureWarning, match="moreh_clip_grad_norm"), expect_error(
        RuntimeError, "The total norm of order"
    ):
        ttnn.moreh_clip_grad_norm([tt_grad], 1.0, norm_type, error_if_nonfinite=True)


@pytest.mark.merge_gate
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
def test_moreh_clip_grad_norm_negative_order_zero_element(fp32_dest_acc_en, device):
    # For p = -2 a zero element makes Sum|x|^p infinite, so the norm is 0, as in torch, and error_if_nonfinite passes.
    torch.manual_seed(0)
    grad = (torch.rand(1, 1, 32, 32) + 0.5).bfloat16()
    grad[0, 0, 0, 0] = 0.0
    tt_grad = create_ttnn_tilized_tensor(grad, device, ttnn.bfloat16)
    with pytest.warns(FutureWarning, match="moreh_clip_grad_norm"):
        total_norm = ttnn.moreh_clip_grad_norm(
            [tt_grad],
            1.0,
            -2.0,
            error_if_nonfinite=True,
            compute_kernel_config=get_compute_kernel_options(fp32_dest_acc_en),
        )
    assert ttnn.to_torch(total_norm).reshape(-1)[0].item() == 0.0


@pytest.mark.merge_gate
@pytest.mark.parametrize("fast_runtime_mode", [True, False])
def test_moreh_clip_grad_norm_deprecation_warning_points_at_caller(fast_runtime_mode, device):
    tt_grad = create_ttnn_tilized_tensor(torch.rand(1, 1, 32, 32).bfloat16(), device, ttnn.bfloat16)
    with ttnn.manage_config("enable_fast_runtime_mode", fast_runtime_mode):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1
            ttnn.moreh_clip_grad_norm([tt_grad], 1.0)
    deprecations = [
        w for w in record if issubclass(w.category, FutureWarning) and "moreh_clip_grad_norm" in str(w.message)
    ]
    assert [(w.filename, w.lineno) for w in deprecations] == [(__file__, call_line)]
