# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import struct
import torch
import pytest
import ttnn
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import data_gen_with_range, compare_pcc
from tests.ttnn.utils_for_testing import (
    assert_with_pcc,
    assert_with_ulp,
    assert_allclose,
    flush_subnormal_values_to_zero,
)
from tests.ttnn.unit_tests.operations.eltwise.test_unary_pow import generate_clean_bf16_tensor

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize("exponent", [0.5, 2.0, 4])
def test_unary_pow_ttnn(input_shapes, exponent, device):
    in_data, input_tensor = data_gen_with_range(input_shapes, -100, 100, device)
    _, output_tensor = data_gen_with_range(input_shapes, -1, 1, device)

    cq_id = 0
    ttnn.pow(input_tensor, exponent, output_tensor=output_tensor, queue_id=cq_id)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    golden_tensor = golden_fn(in_data, exponent)

    comp_pass = compare_pcc([output_tensor], [golden_tensor], pcc=0.9)
    assert comp_pass


# Every case fills the exponent tensor with one value, so the shapes only need to cover tile padding
# and a higher rank. Positive bases are swept over all float32 inputs in
# test_unary_category4_float32.py::test_rpow; the values here keep each sign and integer/non-integer
# class of base and exponent, plus a zero exponent.
@pytest.mark.parametrize(
    "input_shapes",
    ([20, 20], [1, 2, 32, 64, 64]),
)
@pytest.mark.parametrize("input", [10.0, 5.5, -3, -2.5])
@pytest.mark.parametrize("exponent", [2.5, 4, 0, -1.5, -3, -5.5])
# Both input and exponent are -ve and exponent is a non-integer, TT and Torch output = nan
# input = non-zero and exponent = 0, TT and Torch output = 1
# Both input and exponent are 0, TT = 1 and Torch output = 0
def test_binary_pow_scalar_input(input_shapes, input, exponent, device):
    torch_input_tensor_b = torch.full(input_shapes, exponent, dtype=torch.float32)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(input, torch_input_tensor_b)

    cq_id = 0
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.pow(input, input_tensor_b, queue_id=cq_id)
    output = ttnn.to_torch(output)

    assert_with_pcc(torch_output_tensor, output, 0.999)


def generate_torch_tensor(shape, low, high, step=0.0025, dtype=torch.float32):
    num_elements = torch.prod(torch.tensor(shape))
    values = torch.arange(low, high + step, step, dtype=dtype)

    if values.numel() < num_elements:
        values = values.repeat((num_elements // values.numel()) + 1)
    values = values[:num_elements]
    return values.reshape(shape)


@pytest.mark.parametrize(
    "input_shapes",
    [[64, 640], [2, 32, 320], [2, 1, 32, 1024], [1, 1, 32, 32], [1, 3, 320, 384], [1, 2, 32, 64, 128]],
)
def test_binary_sfpu_pow(device, input_shapes):
    torch_input_tensor_a = generate_torch_tensor(input_shapes, -30, 30, step=0.0022)
    torch_input_tensor_b = generate_torch_tensor(input_shapes, -20, 20)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.99


@pytest.mark.parametrize(
    "input_shapes",
    [[64, 640], [2, 32, 320], [2, 1, 1024, 1024], [1, 1, 32, 32], [1, 3, 320, 384], [1, 2, 32, 64, 64]],
)
def test_binary_sfpu_pow_bf16(device, input_shapes):
    torch_input_tensor_a = generate_torch_tensor(input_shapes, -30, 30, step=0.0021, dtype=torch.bfloat16)
    torch_input_tensor_b = generate_torch_tensor(input_shapes, -20, 20, dtype=torch.bfloat16)
    torch_output_tensor = torch.pow(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.99


@pytest.mark.parametrize(
    "input_shapes",
    [[2, 1, 32, 1024], [1, 3, 320, 384], [1, 2, 32, 64, 128], [1, 1, 32, 64]],
)
def test_binary_sfpu_pow_pos(device, input_shapes):
    torch_input_tensor_a = generate_torch_tensor(input_shapes, 0, 30, step=0.0111)
    torch_input_tensor_b = generate_torch_tensor(input_shapes, -20, 20)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.99


@pytest.mark.parametrize(
    "input_shapes",
    [[2, 1, 32, 1024], [1, 3, 320, 384], [1, 2, 32, 64, 128]],
)
def test_binary_sfpu_pow_neg(device, input_shapes):
    torch_input_tensor_a = generate_torch_tensor(input_shapes, -30, 0, step=0.0111)
    torch_input_tensor_b = generate_torch_tensor(input_shapes, 0, 10)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.99


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_binary_pow(device, dtype):
    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    x_torch = torch.tensor([[0.98828125, 0.47851562, 1.1875, -1.59375]], dtype=torch_dtype)
    y_torch = torch.tensor([[0.0751953125, 0.53125, -0.6640625, 0.1533203125]], dtype=torch_dtype)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    z_torch = golden_fn(x_torch, y_torch)
    x_tt = ttnn.from_torch(x_torch, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    y_tt = ttnn.from_torch(y_torch, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    z_tt_pow = ttnn.pow(x_tt, y_tt)
    tt_out = ttnn.to_torch(z_tt_pow)
    # output - bfloat16
    # Due to HW limitations for bfloat16 dtype, NaN value gets packed as inf.
    # z_tt_pow ttnn.Tensor([[ 0.99609,  0.67969,  ...,  0.89844,      inf]])
    # z_torch tensor([[1.0000, 0.6758, 0.8906,    nan]], dtype=torch.bfloat16)
    # output - float32
    # z_tt_pow ttnn.Tensor([[ 0.99930,  0.68274,  ...,  0.90147,      nan]])
    # z_torch tensor([[0.9991, 0.6760, 0.8922,    nan]])

    status = ttnn.pearson_correlation_coefficient(z_torch, tt_out) >= 0.99
    assert status


@pytest.mark.parametrize(
    "input_shapes",
    (
        [32, 64],
        [1, 128, 96],
        [5, 3, 64, 128],
    ),
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_binary_sfpu_pow_bug(device, input_shapes, dtype):
    torch.manual_seed(0)
    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    torch_input_tensor_a = torch.randn(input_shapes, dtype=torch_dtype)
    torch_input_tensor_b = torch.randn(input_shapes, dtype=torch_dtype)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.999


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_binary_sfpu_accuracy(device, dtype):
    torch.manual_seed(0)

    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    torch_input_tensor_a = torch.tensor([[10.0, 10.0, 9.0, 9.0, 5.0, 100000, 10.0, 10.0, 2.0, 2.0]], dtype=torch_dtype)
    torch_input_tensor_b = torch.tensor([[2.0, 3.0, 2.0, 3.0, 3.0, 1.7984, -1.0, -2.0, 1.0, 10.0]], dtype=torch_dtype)

    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    if dtype == "bfloat16":
        assert_with_ulp(expected_result=torch_output_tensor, actual_result=output, ulp_threshold=1)
    else:
        assert_allclose(torch_output_tensor, output, rtol=0.005, atol=1e-3)  # Ensures > 99.5% accuracy


@pytest.mark.parametrize("binary", [True, False], ids=["binary", "unary"])
def test_pow_fp32_base_near_one(device, binary):
    """log2's argument reduction must not cancel for bases within a few ULP of 1.0.

    The reduction forms z = (m - 1) / (m + 1). Writing the numerator as m * recip - recip
    subtracts two quantities that agree to ~24 bits when the base is near 1.0, and pow scales
    whatever is left: that form measured 250 ULP at this exponent, against the 3 ULP this op
    documents. Keeping the subtract separate is exact, m being inside [0.5, 2] by Sterbenz.

    The reference is evaluated in float64 and rounded once, since computing it in float32 would
    reproduce the very cancellation under test.
    """
    exponent = 1000.0
    k = torch.arange(-32, 33, dtype=torch.float64)
    bases = (1.0 + k[k != 0] * 2.0**-23).to(torch.float32).reshape(1, -1)
    golden = torch.pow(bases.to(torch.float64), exponent).to(torch.float32)

    a = ttnn.from_torch(bases, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if binary:
        b = ttnn.from_torch(
            torch.full_like(bases, exponent), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
        )
        output = ttnn.pow(a, b)
    else:
        output = ttnn.pow(a, exponent)

    assert_with_ulp(expected_result=golden, actual_result=ttnn.to_torch(output), ulp_threshold=3)


def test_special_input_fp32(device):
    a = torch.tensor(
        [[1.0, 0.999, 0.999, 0.999, 0.999, 0.234, 0.985, 1.456, 0.0, -1.0, 1.2, -5.3, 6.7, 9.8, -10.9, 5.999]],
        dtype=torch.float32,
    )
    b = torch.tensor(
        [[0.999, 1.0, 2.0, 3.0, 9.0, 0.123, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )

    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(a, b)

    input_tensor_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)
    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output, ulp_threshold=2)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_pow_rpow_zero_base_special_cases(device, dtype):
    # Needs its own inputs: the shared generators strip ±0 before any caller sees them.
    # Asserts exact equality, not allclose — a regressed 2**(-127p) is ~7.7e-20 at p=0.5,
    # well inside any absolute tolerance this file uses elsewhere.
    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    shape = [1, 1, 32, 32]
    positive_exponents = (1e-4, 0.01, 0.25, 0.5, 1.0 / 3.0, 0.75, 0.99, 1.5, 3.0, 4.0)

    def assert_zero_power_undefined(out):
        if dtype == "float32":
            assert torch.isnan(out).all()
        else:
            # bf16 dest reads back as inf rather than the NaN the kernel writes
            # (tenstorrent/tt-llk#675), so only non-finiteness is assertable here.
            assert (~torch.isfinite(out)).all()

    def assert_zero_power_negative_binary(out):
        if dtype == "float32":
            # Torch gives +inf for pow(0, y < 0).
            assert torch.isinf(out).all() and (out > 0).all()
        else:
            assert (~torch.isfinite(out)).all()

    for exponent in positive_exponents:
        exp_t = torch.full(shape, exponent, dtype=torch_dtype)
        tt_exp = ttnn.from_torch(exp_t, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        # rpow scalar base is always +0; one run per exponent covers that kernel.
        rpow_out = ttnn.to_torch(ttnn.rpow(tt_exp, 0.0))
        assert torch.equal(
            rpow_out, torch.zeros_like(rpow_out)
        ), f"rpow({exponent}, 0.0) = {rpow_out.flatten()[0].item()}"

        for base_val in (0.0, -0.0):
            zeros = torch.full(shape, base_val, dtype=torch_dtype)
            tt_zeros = ttnn.from_torch(zeros, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
            unary_out = ttnn.to_torch(ttnn.pow(tt_zeros, exponent))
            assert torch.equal(
                unary_out, torch.zeros_like(unary_out)
            ), f"unary pow({base_val}, {exponent}) = {unary_out.flatten()[0].item()}"

            binary_out = ttnn.to_torch(ttnn.pow(tt_zeros, tt_exp))
            assert torch.equal(
                binary_out, torch.zeros_like(binary_out)
            ), f"binary pow({base_val}, {exponent}) = {binary_out.flatten()[0].item()}"

    tt_zeros = ttnn.from_torch(
        torch.zeros(shape, dtype=torch_dtype), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    # Scalar 0.0 is an integer exponent → power_iterative, not the SFPU kernel.
    unary_zero_exp = ttnn.to_torch(ttnn.pow(tt_zeros, 0.0))
    assert torch.equal(unary_zero_exp, torch.ones_like(unary_zero_exp))

    tt_zero_exp = ttnn.from_torch(
        torch.zeros(shape, dtype=torch_dtype), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    binary_zero_exp = ttnn.to_torch(ttnn.pow(tt_zeros, tt_zero_exp))
    assert torch.equal(binary_zero_exp, torch.ones_like(binary_zero_exp))

    unary_neg = ttnn.to_torch(ttnn.pow(tt_zeros, -1.5))
    assert_zero_power_undefined(unary_neg)

    tt_neg_zero = ttnn.from_torch(
        torch.full(shape, -0.0, dtype=torch_dtype), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_neg_exp = ttnn.from_torch(
        torch.full(shape, -1.5, dtype=torch_dtype), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    binary_neg = ttnn.to_torch(ttnn.pow(tt_zeros, tt_neg_exp))
    binary_neg_zero = ttnn.to_torch(ttnn.pow(tt_neg_zero, tt_neg_exp))
    # Deliberately disagrees with the scalar-exponent assertion above: unary pow(0, -1.5)
    # still returns NaN while the binary form now returns +inf, so the same math answers
    # differently depending on how the exponent is passed. Torch gives +inf for both, so
    # unary is the wrong one. Fixing it needs the exponent threaded into
    # power_tile_init(), which takes no arguments today, so this is deferred rather than
    # intended. See tenstorrent/tt-metal#53922.
    assert_zero_power_negative_binary(binary_neg)
    assert_zero_power_negative_binary(binary_neg_zero)

    rpow_neg = ttnn.to_torch(ttnn.rpow(tt_neg_exp, 0.0))
    assert_zero_power_negative_binary(rpow_neg)

    rpow_pos_zero_exp = ttnn.to_torch(ttnn.rpow(tt_zeros, 0.0))
    rpow_neg_zero_exp = ttnn.to_torch(ttnn.rpow(tt_neg_zero, 0.0))
    assert torch.equal(rpow_pos_zero_exp, torch.ones_like(rpow_pos_zero_exp)), "pow(+0.0, +0.0) should be 1"
    if dtype == "float32":
        assert torch.equal(rpow_neg_zero_exp, torch.ones_like(rpow_neg_zero_exp)), "pow(+0.0, -0.0) should be 1"
    else:
        assert (~torch.isfinite(rpow_neg_zero_exp)).all(), "pow(+0.0, -0.0) is NaN on bf16"


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def pow_result_matches(got, want):
    if want != want:
        return got != got
    if want == 0.0 and got == 0.0:
        return _bits(got) == _bits(want)
    return got == want


ZERO_BASE_EXPONENTS = [
    -3.0,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    -0.1,
    -0.0,
    0.0,
    0.1,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    float("inf"),
    float("-inf"),
    float("nan"),
    -float("nan"),
    torch.finfo(torch.float32).tiny,
    -torch.finfo(torch.float32).tiny,
]


@pytest.mark.parametrize("base", [0.0, -0.0])
def test_binary_pow_fp32_base_zero(base, device):
    torch_input_tensor_a = torch.full((len(ZERO_BASE_EXPONENTS),), base, dtype=torch.float32)
    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    torch_input_tensor_b = torch.tensor(ZERO_BASE_EXPONENTS, dtype=torch.float32)
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    golden_function = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_function(torch_input_tensor_a, torch_input_tensor_b)

    output_tensor = ttnn.pow(input_tensor_a, input_tensor_b)
    output_tensor = ttnn.to_torch(output_tensor)

    for exponent, got, want in zip(ZERO_BASE_EXPONENTS, output_tensor.flatten(), torch_output_tensor.flatten()):
        assert pow_result_matches(
            got.item(), want.item()
        ), f"pow({base}, {exponent}): got {got.item()}, expected {want.item()}"


INF_BASE_EXPONENTS = [
    -16_777_215.0,
    -32_769.0,
    32_768.5,
    32_769.0,
    16_777_215.0,
    16_777_216.0,
    -3.0,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    -0.1,
    -0.0,
    0.0,
    0.1,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    float("inf"),
    float("-inf"),
    float("nan"),
    -float("nan"),
    torch.finfo(torch.float32).tiny,
    -torch.finfo(torch.float32).tiny,
]


@pytest.mark.parametrize("base", [float("inf"), float("-inf")])
def test_binary_pow_fp32_base_inf(base, device):
    # setexp/exexp decode an infinite base as mantissa 1 with exponent 128, so
    # pow(inf, 0.5) used to come back as 2**64 instead of inf.
    torch_input_tensor_a = torch.full((len(INF_BASE_EXPONENTS),), base, dtype=torch.float32)
    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    torch_input_tensor_b = torch.tensor(INF_BASE_EXPONENTS, dtype=torch.float32)
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    golden_function = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_function(torch_input_tensor_a, torch_input_tensor_b)

    output_tensor = ttnn.pow(input_tensor_a, input_tensor_b)
    output_tensor = ttnn.to_torch(output_tensor)

    for exponent, got, want in zip(INF_BASE_EXPONENTS, output_tensor.flatten(), torch_output_tensor.flatten()):
        if abs(exponent) > 32767:
            # The kernel takes the parity of the exponent from an int16, so only the magnitude is checked here.
            got, want = got.abs(), want.abs()
        assert pow_result_matches(
            got.item(), want.item()
        ), f"pow({base}, {exponent}): got {got.item()}, expected {want.item()}"


@pytest.mark.parametrize("exponent", [-0.5, 0.5, 3.0])
def test_rpow_fp32_base_inf(exponent, device):
    exponent_tensor = torch.full((32, 32), exponent, dtype=torch.float32)
    tt_exponent = ttnn.from_torch(
        exponent_tensor,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    torch_output_tensor = torch.pow(torch.tensor(float("inf")), exponent_tensor)
    output_tensor = ttnn.to_torch(ttnn.rpow(tt_exponent, float("inf")))

    assert pow_result_matches(
        output_tensor.flatten()[0].item(), torch_output_tensor.flatten()[0].item()
    ), f"rpow({exponent}, inf): got {output_tensor.flatten()[0].item()}, expected {torch_output_tensor.flatten()[0].item()}"


NAN = float("nan")
# (base, exponent): a NaN operand gives NaN, except pow(NaN, +-0) = pow(1, NaN) = 1.
NAN_OPERAND_CASES = [
    (NAN, 2.0),
    (NAN, 0.5),
    (NAN, -1.5),
    (NAN, 3.0),
    (NAN, 0.0),
    (NAN, -0.0),
    (NAN, float("inf")),
    (NAN, NAN),
    (2.0, NAN),
    (0.5, NAN),
    (-2.0, NAN),
    (1.0, NAN),
    (0.0, NAN),
    (float("inf"), NAN),
    (1.0, 2.0),
]


def test_binary_pow_fp32_nan_operands(device):
    # setexp turns a NaN base or exponent into a finite value in the log2 step; pow(NaN, 2) used to be finite.
    dtype, torch_dtype = ttnn.float32, torch.float32
    torch_base = torch.tensor([b for b, _ in NAN_OPERAND_CASES], dtype=torch_dtype)
    torch_exponent = torch.tensor([e for _, e in NAN_OPERAND_CASES], dtype=torch_dtype)

    def to_device(tensor):
        return ttnn.from_torch(tensor, dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)

    got = ttnn.to_torch(ttnn.pow(to_device(torch_base), to_device(torch_exponent))).flatten()
    want = torch.pow(torch_base, torch_exponent)

    for (base, exponent), g, w in zip(NAN_OPERAND_CASES, got, want):
        assert pow_result_matches(g.item(), w.item()), f"pow({base}, {exponent}): got {g.item()}, expected {w.item()}"


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_pow_determinism(device, dtype):
    torch.manual_seed(0)

    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)

    shape = [512, 512]

    torch_a = torch.randn(shape, dtype=torch_dtype)
    torch_b = torch.randn(shape, dtype=torch_dtype)

    # Run the operations twice, and check that results are the same
    # This ensures that, by default, ttnn.pow is deterministic (expected behavior from MLIR)

    ttnn_a = ttnn.from_torch(torch_a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_b = ttnn.from_torch(torch_b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    # First round
    ttnn_result_1 = ttnn.pow(ttnn_a, ttnn_b)
    ttnn_result_1_torch = ttnn.to_torch(ttnn_result_1)

    # Second round
    ttnn_result_2 = ttnn.pow(ttnn_a, ttnn_b)
    ttnn_result_2_torch = ttnn.to_torch(ttnn_result_2)

    mask = torch.isnan(ttnn_result_1_torch) | torch.isnan(ttnn_result_2_torch)
    assert torch.equal(ttnn_result_1_torch[~mask], ttnn_result_2_torch[~mask])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_binary_sfpu_accuracy_pos(device, dtype):
    torch.manual_seed(0)

    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)

    def gen_uniform(shape, dtype, a, b):
        tensor = torch.rand(shape, dtype=dtype)
        tensor = tensor * (b - a) + a
        return tensor

    torch_input_tensor_a = gen_uniform([256, 256], torch_dtype, 1e-9, 1e3)
    torch_input_tensor_b = gen_uniform([256, 256], torch_dtype, 0.125, 4)

    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    if dtype == "bfloat16":
        assert_with_ulp(expected_result=torch_output_tensor, actual_result=output, ulp_threshold=5)
    else:
        assert_allclose(torch_output_tensor, output, rtol=0.02, atol=1e-5)  # Ensure > 98% accuracy


@pytest.mark.parametrize(
    "input_a, input_b",
    [
        ([32, 64], [32, 64]),
        ([1, 128, 96], [1, 128, 1]),
        ([5, 3, 1, 128], [5, 1, 64, 128]),
        ([2, 1, 1, 1, 1], [2, 1, 2, 64, 128]),
        ([], [128]),
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_binary_ng_pow(device, input_a, input_b, dtype):
    torch.manual_seed(0)
    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    torch_input_tensor_a = torch.randn(input_a, dtype=torch_dtype)
    torch_input_tensor_b = torch.randn(input_b, dtype=torch_dtype)
    golden_fn = ttnn.get_golden_function(ttnn.pow)
    torch_output_tensor = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.pow(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    pcc = ttnn.pearson_correlation_coefficient(torch_output_tensor, output)
    assert pcc >= 0.999


# unary power FP32 tests
@pytest.mark.parametrize("exponent", [2.0, -2.0, -3.56, 0.5, -0.5, -0.566, -2])
def test_pow(exponent, device):
    torch.manual_seed(42)

    torch_base = torch.rand([4, 4], dtype=torch.float32)
    torch_output = torch.pow(torch_base, exponent)
    ttnn_base = ttnn.from_torch(torch_base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_output = ttnn.pow(ttnn_base, exponent)
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_allclose(torch_output, ttnn_output, atol=2.5e-4, rtol=5e-7)


# Dense log-spaced base sweep accuracy for non-integer exponents (issue #49625).
# fp32 pow(x, y) must stay < 3 ULP for the CogVideo/DeepSeek regime x in [0.5, 50000],
# while integer exponents stay bit-exact (0 ULP). Covers the long-mantissa 1.7984 case.
@pytest.mark.parametrize("exponent", [0.5, 1.5, 1.7984, 2.5])
def test_unary_pow_fp32_ulp_noninteger(exponent, device):
    base = torch.logspace(-0.3, 4.7, 1024, dtype=torch.float32).reshape(32, 32)  # ~0.5 .. ~50000
    golden = torch.pow(base, exponent)

    tt_base = ttnn.from_torch(base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_out = ttnn.pow(tt_base, exponent)
    result = ttnn.to_torch(tt_out)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=3)


@pytest.mark.parametrize("exponent", [2.0, 3.0])
def test_unary_pow_fp32_ulp_integer_exact(exponent, device):
    base = torch.logspace(-0.3, 4.7, 1024, dtype=torch.float32).reshape(32, 32)
    golden = torch.pow(base, exponent)

    tt_base = ttnn.from_torch(base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_out = ttnn.pow(tt_base, exponent)
    result = ttnn.to_torch(tt_out)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=0)


# Overflow must saturate to +inf, not wrap. The non-integer fp32 path scales by 2**k via
# setexp, which writes the 8-bit exponent field and wraps instead of saturating, so a
# missing clamp turns an overflowing result into a finite garbage value. Exponents are
# non-integer on purpose: integer exponents take a separate exact iterative path that is
# not affected. base=50000, y=9.5 gives ~1e42 -> +inf in fp32. Covers both the unary
# (scalar y) and binary (tensor y) paths, which apply the 2**k scale independently.
@pytest.mark.parametrize("exponent", [9.5, 20.5, 50.5])
def test_unary_pow_fp32_overflow_to_inf(exponent, device):
    base = torch.full((32, 32), 50000.0, dtype=torch.float32)
    golden = torch.pow(base, exponent)
    assert torch.isinf(golden).all()  # sanity: this exponent really overflows fp32

    tt_base = ttnn.from_torch(base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.pow(tt_base, exponent))

    assert torch.isinf(result).all(), "overflow wrapped to a finite value instead of +inf"
    assert (result > 0).all(), "overflow produced -inf/NaN instead of +inf"


@pytest.mark.parametrize("exponent", [9.5, 20.5, 50.5])
def test_binary_pow_fp32_overflow_to_inf(exponent, device):
    base = torch.full((32, 32), 50000.0, dtype=torch.float32)
    exp = torch.full((32, 32), exponent, dtype=torch.float32)
    golden = torch.pow(base, exp)
    assert torch.isinf(golden).all()  # sanity: this exponent really overflows fp32

    tt_base = ttnn.from_torch(base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_exp = ttnn.from_torch(exp, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))

    assert torch.isinf(result).all(), "overflow wrapped to a finite value instead of +inf"
    assert (result > 0).all(), "overflow produced -inf/NaN instead of +inf"


@pytest.mark.parametrize("exponent", [0.25, 0.5, 0.75, -0.25, -0.5, -0.75])
def test_pow_arange_masking_fp32(exponent, device):
    tt_input = generate_clean_bf16_tensor(torch.float32)

    tt_input = flush_subnormal_values_to_zero(tt_input)
    in_range = (tt_input.abs() >= 1e-4) & (tt_input.abs() <= 1e4)
    tt_input = tt_input[in_range]

    tt_in = ttnn.from_torch(
        tt_input,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    golden_function = ttnn.get_golden_function(ttnn.pow)
    golden = golden_function(tt_input, exponent, device=device)

    tt_result = ttnn.pow(tt_in, exponent)
    result = ttnn.to_torch(tt_result)
    result = flush_subnormal_values_to_zero(result)
    golden = flush_subnormal_values_to_zero(golden)

    assert_allclose(golden, result, atol=5e-4, rtol=8e-7)


# fp32 accuracy of pow(tensor, tensor), pow(tensor, scalar) and rpow when |y * log2(x)| is large.
# The kernels compute 2**(y * log2|x|); an error in log2|x| reaches the result multiplied by |y|,
# so these sweeps go up to |y * log2 x| = 126 with |y| up to 2**15. The golden is torch pow in
# float64 on the exact fp32 inputs, rounded once to fp32. The distance is counted in representable
# fp32 values, so a wrong sign fails it. Only finite normal results with a normal base are
# compared: subnormal results flush to zero on store. (assert_with_ulp has no lane mask or percentile.)
def _pow_fp32_ulp_distance(base, exponent, actual):
    def ordinal(t):
        bits = t.to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
        return torch.where(bits < 0, -(2**31) - bits, bits)

    base = base.to(torch.float32).reshape(-1)
    exponent = exponent.to(torch.float32).reshape(-1).expand_as(base)
    golden = torch.pow(base.to(torch.float64), exponent.to(torch.float64)).to(torch.float32)
    tiny = torch.finfo(torch.float32).tiny
    mask = torch.isfinite(golden) & (golden.abs() >= tiny) & (base.abs() >= tiny)
    actual = actual.to(torch.float32).reshape(-1)
    return (ordinal(actual[mask]) - ordinal(golden[mask])).abs()


def _assert_ulp_stats(ulp, max_ulp, p99_ulp=None):
    assert ulp.numel() > 0
    worst = int(ulp.max())
    assert worst <= max_ulp, f"max {worst} ULP > {max_ulp}"
    if p99_ulp is not None:
        p99 = float(torch.quantile(ulp.to(torch.float64), 0.99))
        assert p99 <= p99_ulp, f"p99 {p99} ULP > {p99_ulp}"


@pytest.mark.parametrize(
    "abs_exponent_range, max_ulp, p99_ulp",
    [((2.5, 32.0), 3, None), ((2.5, 32768.0), 8, 2)],
    ids=["abs_y_le_32", "abs_y_le_2pow15"],
)
def test_binary_pow_fp32_ulp_large_exponent(abs_exponent_range, max_ulp, p99_ulp, device):
    gen = torch.Generator().manual_seed(1)
    n = 1 << 20
    lo, hi = abs_exponent_range
    # |y| log-uniform in [lo, hi] with a random sign, y * log2(x) uniform in [-126, 126]
    log2_abs_y = torch.empty(n, dtype=torch.float64).uniform_(math.log2(lo), math.log2(hi), generator=gen)
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(torch.float64)
    exponent = (sign * torch.exp2(log2_abs_y)).to(torch.float32)
    z = torch.empty(n, dtype=torch.float64).uniform_(-126.0, 126.0, generator=gen)
    base = torch.exp2(z / exponent.to(torch.float64)).to(torch.float32)

    shape = (1, 1, 1024, 1024)
    tt_base = ttnn.from_torch(base.reshape(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_exp = ttnn.from_torch(exponent.reshape(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))

    _assert_ulp_stats(_pow_fp32_ulp_distance(base, exponent, result), max_ulp, p99_ulp)


@pytest.mark.parametrize("exponent", [4.0, 5.0, 10.0, 16.0, 31.0, 33.3, 100.0, 127.0, -10.0])
def test_unary_pow_fp32_ulp_large_exponent(exponent, device):
    gen = torch.Generator().manual_seed(2)
    lim = 126.0 / abs(exponent)
    base = torch.exp2(torch.empty(1 << 16, dtype=torch.float64).uniform_(-lim, lim, generator=gen)).to(torch.float32)

    tt_base = ttnn.from_torch(base.reshape(1, 1, 256, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.pow(tt_base, exponent))

    exponent_fp32 = torch.tensor([exponent], dtype=torch.float32)
    _assert_ulp_stats(_pow_fp32_ulp_distance(base, exponent_fp32, result), 4)


@pytest.mark.parametrize("base", [0.9, 1.1, 2.5, 10.0])
def test_rpow_fp32_ulp_large_exponent(base, device):
    gen = torch.Generator().manual_seed(3)
    base_fp32 = torch.tensor([base], dtype=torch.float32)
    lim = 125.0 / abs(math.log2(base_fp32.item()))
    exponent = torch.empty(1 << 16, dtype=torch.float64).uniform_(-lim, lim, generator=gen).to(torch.float32)

    tt_exp = ttnn.from_torch(
        exponent.reshape(1, 1, 256, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = ttnn.to_torch(ttnn.rpow(tt_exp, base))

    _assert_ulp_stats(_pow_fp32_ulp_distance(base_fp32.expand(exponent.shape), exponent, result), 2)


# Integer exponents other than 0..3 (those take POWER_ITERATIVE) go through the same log2/exp2
# kernel, and the sign of a negative base's result follows the exponent's parity.
@pytest.mark.parametrize("binary", [True, False], ids=["binary", "unary"])
def test_pow_fp32_ulp_integer_exponent(binary, device):
    gen = torch.Generator().manual_seed(4)
    n = 1 << 14
    shape = (1, 1, 128, 128)
    for k in list(range(4, 17)) + list(range(-16, 0)):
        lim = 126.0 / abs(k)
        sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(torch.float64)
        magnitude = torch.exp2(torch.empty(n, dtype=torch.float64).uniform_(-lim, lim, generator=gen))
        base = (sign * magnitude).to(torch.float32)
        exponent = torch.full((n,), float(k), dtype=torch.float32)

        tt_base = ttnn.from_torch(base.reshape(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        if binary:
            tt_exp = ttnn.from_torch(
                exponent.reshape(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
            )
            result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))
        else:
            result = ttnn.to_torch(ttnn.pow(tt_base, float(k)))

        worst = int(_pow_fp32_ulp_distance(base, exponent, result).max())
        assert worst <= 2, f"exponent {k}: max {worst} ULP > 2"


FLT_MAX = torch.finfo(torch.float32).max


# |y| so large that y * log2|x| is far outside the fp32 exponent range (#55129): x = 1 gives 1 and
# every other base saturates to 0 or inf, as IEEE 754 pow does. FLT_MAX is past 0x7F7F8000, where an
# 8-bit rounding of y itself would reach inf.
# The unary cases reach the float kernel because pow(Tensor, float) only takes the integer path for exponents
# int32 can hold (see test_pow_float_exponent_integer_routing).
@pytest.mark.parametrize("binary", [True, False], ids=["binary", "unary"])
@pytest.mark.parametrize(
    "base, exponent, expected",
    [
        (1.0, 1e35, 1.0),
        (1.0, -1e35, 1.0),
        (0.5, 1e35, 0.0),
        (2.0, -1e35, 0.0),
        (2.0, 1e35, float("inf")),
        (0.5, -1e35, float("inf")),
        (0.9, 2e35, 0.0),
        (10.0, -1e36, 0.0),
        (1.0, FLT_MAX, 1.0),
        (1.0, -FLT_MAX, 1.0),
        (0.5, FLT_MAX, 0.0),
        (2.0, -FLT_MAX, 0.0),
        (10.0, FLT_MAX, float("inf")),
    ],
)
def test_pow_fp32_huge_exponent(base, exponent, expected, binary, device):
    torch_base = torch.full((32, 32), base, dtype=torch.float32)
    tt_base = ttnn.from_torch(torch_base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if binary:
        torch_exp = torch.full((32, 32), exponent, dtype=torch.float32)
        tt_exp = ttnn.from_torch(torch_exp, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))
    else:
        result = ttnn.to_torch(ttnn.pow(tt_base, exponent))
    assert (result == expected).all(), f"pow({base}, {exponent}) = {result.flatten()[0].item()}, expected {expected}"


# pow(Tensor, float) takes the integer path only for an integral exponent that int32 can hold. A float-to-int32
# conversion of anything larger is undefined, and a compiler that dropped the round trip sent 1e35, FLT_MAX and
# inf to the integer path as -2^31 (#67291). An INT32 base shows the routing: the float path rejects it with
# "requires an integral exponent", the integer path rejects a negative exponent by value.
@pytest.mark.parametrize(
    "exponent, message",
    [
        (1e35, "requires an integral exponent"),
        (-1e35, "requires an integral exponent"),
        (FLT_MAX, "requires an integral exponent"),
        (float("inf"), "requires an integral exponent"),
        (float("-inf"), "requires an integral exponent"),
        (2.0**31, "requires an integral exponent"),
        (2.5, "requires an integral exponent"),
        (-(2.0**31), "negative integer powers are not allowed, got -2147483648"),
    ],
)
def test_pow_float_exponent_integer_routing(exponent, message, device, expect_error):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("integer pow is not supported on Quasar")
    tt_base = ttnn.from_torch(
        torch.full((32, 32), 2, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, message):
        ttnn.pow(tt_base, exponent)


def test_pow_float_exponent_largest_int32_takes_integer_path(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("integer pow is not supported on Quasar")
    # 2147483520 is the largest float below 2^31, so it is an int32 exponent: 1 to that power stays 1.
    tt_base = ttnn.from_torch(
        torch.ones((32, 32), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device
    )
    assert torch.equal(ttnn.to_torch(ttnn.pow(tt_base, 2147483520.0)), torch.ones((32, 32), dtype=torch.int32))


# y = +-inf: 0 or +inf for a base other than 1, as IEEE 754 pow. Splitting y left inf - inf, and the clamps
# turned the sign of that NaN into the result: 2**inf gave 0 on Wormhole and 2**-inf gave inf on both
# architectures. The unary cases reach the float kernel as the huge exponents above do.
@pytest.mark.parametrize("mode", ["binary", "unary", "rpow"])
@pytest.mark.parametrize("base", [2.0, 0.5, 10.0, 0.9])
@pytest.mark.parametrize("exponent", [float("inf"), float("-inf")])
def test_pow_fp32_infinite_exponent(base, exponent, mode, device):
    expected = math.pow(base, exponent)
    torch_base = torch.full((32, 32), base, dtype=torch.float32)
    torch_exp = torch.full((32, 32), exponent, dtype=torch.float32)
    tt_base = ttnn.from_torch(torch_base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_exp = ttnn.from_torch(torch_exp, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if mode == "binary":
        result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))
    elif mode == "unary":
        result = ttnn.to_torch(ttnn.pow(tt_base, exponent))
    else:
        result = ttnn.to_torch(ttnn.rpow(tt_exp, base))
    assert (result == expected).all(), f"pow({base}, {exponent}) = {result.flatten()[0].item()}, expected {expected}"


# A result below the smallest normal fp32 must flush to 0, not wrap to NaN through the exponent
# field (#57446).
@pytest.mark.parametrize("binary", [True, False], ids=["binary", "unary"])
@pytest.mark.parametrize(
    "base, exponent",
    [
        (0.1, 1000.0),
        (0.003813433460891247, 291.2920227050781),
        (5.8008667314091156e-11, 115.76145935058594),
        (0.16287973523139954, 48.50807189941406),
        (3.4e38, -3.0),
        (-0.1, 1000.0),
    ],
)
def test_pow_fp32_underflow_to_zero(base, exponent, binary, device):
    torch_base = torch.full((32, 32), base, dtype=torch.float32)
    golden = torch.pow(torch_base.to(torch.float64), exponent)
    assert (golden.abs() < torch.finfo(torch.float32).tiny).all()  # sanity: below the smallest normal fp32

    tt_base = ttnn.from_torch(torch_base, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if binary:
        torch_exp = torch.full((32, 32), exponent, dtype=torch.float32)
        tt_exp = ttnn.from_torch(torch_exp, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        result = ttnn.to_torch(ttnn.pow(tt_base, tt_exp))
    else:
        result = ttnn.to_torch(ttnn.pow(tt_base, exponent))
    assert not torch.isnan(result).any(), "underflow produced NaN instead of flushing to 0"
    assert (result == 0.0).all()
