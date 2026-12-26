# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc, assert_with_ulp
from tt_py_test_utils_common.utility_functions import is_quasar

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device


def _to_device(t, device, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def test_remainder_scalar_honours_activations(device):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16) * 10
    out = ttnn.experimental.quasar.remainder(
        _to_device(x, device), -3.0, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
    )
    # remainder by a negative divisor is <= 0, so a dropped RELU would leave negative values.
    golden = torch.relu(torch.remainder(x.float(), -3.0)).bfloat16()
    assert_with_ulp(expected_result=golden, actual_result=ttnn.to_torch(out), ulp_threshold=1)


def test_remainder_scalar_honours_dtype(device):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16) * 10
    out = ttnn.experimental.quasar.remainder(_to_device(x, device), 3.0, dtype=ttnn.float32)
    assert out.dtype == ttnn.float32
    assert_with_ulp(expected_result=torch.remainder(x.float(), 3.0), actual_result=ttnn.to_torch(out), ulp_threshold=1)


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [((32,), (64,)), ((1, 32), (1, 64)), ((1, 32, 1), (1, 1, 64)), ((32, 1, 1, 1, 1), (1, 1, 1, 1, 64))],
)
def test_outer_low_rank(device, shape_a, shape_b):
    torch.manual_seed(0)
    a = torch.randn(shape_a, dtype=torch.bfloat16)
    b = torch.randn(shape_b, dtype=torch.bfloat16)
    out = ttnn.experimental.quasar.outer(_to_device(a, device), _to_device(b, device))
    golden = torch.outer(a.flatten().float(), b.flatten().float())
    assert_with_pcc(golden, ttnn.to_torch(out).float().reshape(golden.shape), 0.99)


def test_outer_rejects_scalar_input(device, expect_error):
    a = _to_device(torch.tensor(2.0, dtype=torch.bfloat16), device)
    b = _to_device(torch.randn(64, dtype=torch.bfloat16), device)
    with expect_error(RuntimeError, "inputs must be at least 1D"):
        ttnn.experimental.quasar.outer(a, b)


@pytest.mark.parametrize(
    "scalar", [1.5, float("inf"), 2.0**31, 2**31], ids=["fractional", "inf", "out_of_range", "uint32_out_of_range"]
)
def test_remainder_int32_rejects_inexact_scalar(device, scalar, expect_error):
    x = _to_device(torch.randint(-50, 50, (1, 1, 32, 32), dtype=torch.int32), device, dtype=ttnn.int32)
    with expect_error(RuntimeError, "INT32 input needs a finite integral scalar"):
        ttnn.experimental.quasar.remainder(x, scalar)


@pytest.mark.parametrize("op", [ttnn.add, ttnn.experimental.quasar.add], ids=["ttnn", "quasar"])
def test_output_tensor_with_extra_leading_dim_is_rejected(device, op, expect_error):
    a = _to_device(torch.randn(32, 32, dtype=torch.bfloat16), device)
    b = _to_device(torch.randn(32, 32, dtype=torch.bfloat16), device)
    out = _to_device(torch.zeros(5, 32, 32, dtype=torch.bfloat16), device)
    with expect_error(RuntimeError, "does not match the broadcasted output shape"):
        op(a, b, output_tensor=out)


def test_rank7_lhs_with_rank6_rhs(device):
    torch.manual_seed(0)
    a = torch.randn(1, 2, 1, 1, 2, 32, 32, dtype=torch.bfloat16)
    b = torch.randn(2, 1, 1, 2, 32, 32, dtype=torch.bfloat16)
    out = ttnn.experimental.quasar.add(_to_device(a, device), _to_device(b, device))
    assert_with_ulp(
        expected_result=(a.float() + b.float()).bfloat16(), actual_result=ttnn.to_torch(out), ulp_threshold=1
    )


# On Quasar, floor_div with an fp32 operand raises instead of returning wrong results: most elements come out wrong,
# often 0, also when it runs alone. nextafter raises in every format: it steps away from b by a fixed epsilon. bf16
# floor_div, and fp32 floor_div with a scalar, still run.
def _quotient_operands(device, dtype):
    gen = torch.Generator().manual_seed(1234)
    a = torch.rand((64, 64), generator=gen) * 8 - 4
    sign = torch.where(torch.rand((64, 64), generator=gen) < 0.5, -1.0, 1.0)
    b = sign * (torch.rand((64, 64), generator=gen) * 3.5 + 0.5)
    return _to_device(a, device, dtype), _to_device(b, device, dtype)


_COMPOSITE_REFUSALS = {
    "floor_div-float32": ("floor_div", ttnn.float32, "floor_div: float32 is not supported on Quasar"),
    "nextafter-float32": ("nextafter", ttnn.float32, "nextafter is not supported on Quasar"),
    "nextafter-bfloat16": ("nextafter", ttnn.bfloat16, "nextafter is not supported on Quasar"),
}


@pytest.mark.skipif(not is_quasar(), reason="Quasar only: Wormhole and Blackhole keep running these composites")
@pytest.mark.parametrize("name", list(_COMPOSITE_REFUSALS))
def test_composite_raises_on_quasar(device, name, expect_error):
    op, dtype, message = _COMPOSITE_REFUSALS[name]
    a, b = _quotient_operands(device, dtype)
    with expect_error(RuntimeError, message):
        getattr(ttnn.experimental.quasar, op)(a, b)


@pytest.mark.skipif(not is_quasar(), reason="the boundary of a Quasar-only refusal")
@pytest.mark.parametrize("divisor", ["tensor", "scalar"])
def test_bf16_floor_div_runs_on_quasar(device, divisor):
    a, b = _quotient_operands(device, ttnn.bfloat16)
    torch_a = ttnn.to_torch(a).double()
    if divisor == "scalar":
        b, torch_b = 0.75, 0.75
    else:
        torch_b = ttnn.to_torch(b).double()
    got = ttnn.to_torch(ttnn.experimental.quasar.floor_div(a, b)).float()
    assert torch.equal(got, torch.floor(torch_a / torch_b).to(torch.bfloat16).float())


@pytest.mark.skipif(not is_quasar(), reason="Quasar only: the Wormhole and Blackhole case is in test_binary_category5")
def test_bf16_floor_div_exact_on_quasar(device):
    # A truncating bfloat16 multiply puts 7 * (1 / 7) below 1, and a bfloat16 quotient rounds 17.5 / 0.53125 = 32.94
    # up to 33. -1 / 2**30 floors to -1 although -1 - (-1 * 2**30) rounds to 2**30 in float32.
    a = _to_device(torch.tensor([[386.0, 7.0, 14.0, 21.0, 17.5, 29.25, -1.0]]), device)
    b = _to_device(torch.tensor([[3.0, 7.0, 7.0, 7.0, 0.53125, -0.33984375, 2.0**30]]), device)
    floor_div = ttnn.experimental.quasar.floor_div
    assert ttnn.to_torch(floor_div(a, 3.0)).float()[0, :1].tolist() == [128.0]
    assert ttnn.to_torch(floor_div(a, 7.0)).float()[0, 1:4].tolist() == [1.0, 2.0, 3.0]
    assert ttnn.to_torch(floor_div(a, b)).float()[0, 4:].tolist() == [32.0, -87.0, -1.0]
    # Zero and infinite divisors keep the plain floor.
    a = _to_device(torch.tensor([[1.0, -1.0, 5.0]]), device)
    b = _to_device(torch.tensor([[0.0, 0.0, float("inf")]]), device)
    assert ttnn.to_torch(floor_div(a, b)).float()[0, :3].tolist() == [float("inf"), float("-inf"), 0.0]


@pytest.mark.skipif(not is_quasar(), reason="Quasar only: the bfloat16 floor that div takes on Quasar")
def test_bf16_div_floor_zero_and_inf_divisors_on_quasar(device):
    # Through div itself: floor_div's tensor form returns the plain quotient wherever it is infinite, so these
    # divisors would not reach the NaN products in div's bfloat16 floor.
    torch_a = torch.tensor([[1.0, -1.0, 0.0, 5.0]])
    torch_b = torch.tensor([[0.0, 0.0, 0.0, float("inf")]])
    got = ttnn.experimental.quasar.div(_to_device(torch_a, device), _to_device(torch_b, device), rounding_mode="floor")
    expected = torch.floor(torch_a / torch_b)
    torch.testing.assert_close(ttnn.to_torch(got).float()[:, :4], expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not is_quasar(), reason="the boundary of a Quasar-only refusal")
def test_fp32_scalar_floor_div_runs_on_quasar(device):
    a, _ = _quotient_operands(device, ttnn.float32)
    got = ttnn.to_torch(ttnn.experimental.quasar.floor_div(a, 0.5))
    assert torch.equal(got, torch.floor(ttnn.to_torch(a) * 2.0))
