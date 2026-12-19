# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn

import pytest
from tests.ttnn.utils_for_testing import assert_equal, assert_with_ulp

pytestmark = pytest.mark.use_module_device


def create_full_range_tensor(input_shape, dtype, value_ranges):
    num_elements = torch.prod(torch.tensor(input_shape)).item()
    num_ranges = len(value_ranges)
    elements_per_range = num_elements // num_ranges
    leftover = num_elements % num_ranges

    segments = []
    for i, (low, high) in enumerate(value_ranges):
        n = elements_per_range + (1 if i < leftover else 0)
        segments.append(torch.linspace(low, high, steps=n, dtype=dtype))
    return torch.cat(segments).reshape(input_shape)


shape = torch.Size([1, 2, 32, 128])

DIV_RANGES_A = [
    (-100, 100),
    (-300, 300),
    (-750, 500),
    (-1000, 1000),
    (-1e4, 1e4),
    (-1e5, 1e5),
    (-1e7, 1e7),
    (-1e10, 1e10),
    (-1e15, 1e15),
    (1e8, 1e10),
    (1e12, 1e15),
    (-1e10, -1e8),
    (-1e15, -1e12),
    (-1e-5, 1e-5),
    (-1e-10, 1e-10),
]
DIV_RANGES_B = [
    (-50, 200),
    (-400, 600),
    (-2000, 3000),
    (-2e4, 2e4),
    (-3e5, 3e5),
    (-5e6, 5e6),
    (-2e8, 2e8),
    (-8e9, 8e9),
    (-1e14, 1e14),
    (2e8, 5e9),
    (8e11, 8e14),
    (-5e8, -2e7),
    (-8e14, -8e11),
    (-2e-4, 2e-4),
    (-2e-8, 2e-8),
]

MOD_RANGES_A = [
    (-100, 100),
    (-300, 300),
    (-1000, 1000),
    (-1e4, 1e4),
    (-5e4, 5e4),
    (0, 100),
    (-100, 0),
    (-1, 1),
    (-1e-2, 1e-2),
    (-1e-4, 1e-4),
    (50, 5000),
    (-5000, -50),
    (-2e4, 2e4),
    (1, 1e3),
    (-1e3, -1),
]
MOD_RANGES_B = [
    (0.5, 50),
    (1, 200),
    (2, 500),
    (5, 2000),
    (10, 5000),
    (0.5, 10),
    (-50, -0.5),
    (0.25, 4),
    (-4, -0.25),
    (0.01, 2),
    (20, 800),
    (-800, -20),
    (3, 3000),
    (0.5, 100),
    (-100, -0.5),
]


def test_remainder_fp32(device):
    torch_input_tensor_a = create_full_range_tensor(shape, torch.float32, MOD_RANGES_A)
    torch_input_tensor_b = create_full_range_tensor(shape, torch.float32, MOD_RANGES_B)

    golden_fn = ttnn.get_golden_function(ttnn.remainder)
    torch_output = golden_fn(torch_input_tensor_a, torch_input_tensor_b, device=device)

    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output = ttnn.remainder(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    assert torch.allclose(output, torch_output, atol=1e-2, rtol=1e-3, equal_nan=True)


def test_fmod_fp32(device):
    torch_input_tensor_a = create_full_range_tensor(shape, torch.float32, MOD_RANGES_A)
    torch_input_tensor_b = create_full_range_tensor(shape, torch.float32, MOD_RANGES_B)

    golden_fn = ttnn.get_golden_function(ttnn.fmod)
    torch_output = golden_fn(torch_input_tensor_a, torch_input_tensor_b, device=device)

    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output = ttnn.fmod(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    assert torch.allclose(output, torch_output, atol=1e-2, rtol=1e-3, equal_nan=True)


def test_div_no_nan_fp32(device):
    torch.manual_seed(0)
    torch_input_tensor_a = create_full_range_tensor(shape, torch.float32, DIV_RANGES_A)
    torch_input_tensor_b = create_full_range_tensor(shape, torch.float32, DIV_RANGES_B)
    # No-nan behavior
    b_flat = torch_input_tensor_b.flatten()
    b_flat[::101] = 0.0
    torch_input_tensor_b = b_flat.reshape(shape)

    golden_fn = ttnn.get_golden_function(ttnn.div_no_nan)

    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    torch_output = golden_fn(torch_input_tensor_a, torch_input_tensor_b)

    output = ttnn.div_no_nan(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)
    assert_with_ulp(expected_result=torch_output, actual_result=output, ulp_threshold=1, allow_nonfinite=True)


@pytest.mark.parametrize("op", [ttnn.div_no_nan, ttnn.divide])
def test_div_fp32_quotient_refinement(device, op):
    # Scale both adversarial pairs across the normal exponent range. Refining
    # unscaled operands loses a subnormal residual even when a, b and a/b are normal.
    a = torch.tensor([0x4F518358, 0x3FCF913C], dtype=torch.int32).view(torch.float32).double()
    b = torch.tensor([0x4EDD39E7, 0x3FE28788], dtype=torch.int32).view(torch.float32).double()
    shifts = torch.arange(-126, 127)[:, None] - torch.tensor([31, 0])
    a, b = torch.ldexp(a, shifts).float().flatten(), torch.ldexp(b, shifts).float().flatten()
    normal = (a >= torch.finfo(torch.float32).tiny) & (b >= torch.finfo(torch.float32).tiny)
    a, b = a[normal], b[normal]
    a, b = torch.cat([a, -a, a, -a]), torch.cat([b, b, -b, -b])
    a, b = a.repeat(2)[:2048].reshape(64, 32), b.repeat(2)[:2048].reshape(64, 32)
    input_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(op(input_a, input_b))
    expected = (a.double() / b.double()).float()
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=1)


@pytest.mark.parametrize("op", [ttnn.div_no_nan, ttnn.divide])
def test_div_fp32_random_exponents(device, op):
    generator = torch.Generator().manual_seed(58228)
    a = torch.randint(0x00800000, 0x7F800000, (65536,), generator=generator, dtype=torch.int32).view(torch.float32)
    b = torch.randint(0x00800000, 0x7F800000, (65536,), generator=generator, dtype=torch.int32).view(torch.float32)
    a[::2], b[::3] = -a[::2], -b[::3]
    expected = (a.double() / b.double()).float()
    normal = torch.isfinite(expected) & (expected.abs() >= torch.finfo(torch.float32).tiny)
    # Keep a fixed, tile-aligned shape without making accuracy claims about FTZ results.
    a, b = torch.where(normal, a, 1.0).reshape(2048, 32), torch.where(normal, b, 1.0).reshape(2048, 32)
    expected = (a.double() / b.double()).float()
    input_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(op(input_a, input_b))
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=1)


@pytest.mark.parametrize("op", [ttnn.div_no_nan, ttnn.divide])
def test_div_fp32_mantissa_refinement(device, op):
    # Sweep near the reciprocal seed's worst error, varying both mantissas.
    # With one reciprocal Newton step, a separately rounded residual multiply
    # on Wormhole fails this at 2 ULP.
    bits = torch.arange(1 << 18, dtype=torch.int32)
    a = (((bits * 1664525 + 1013904223) & 0x7FFFFF) | 0x3F800000).view(torch.float32).reshape(8192, 32)
    b = (bits | 0x3F800000).view(torch.float32).reshape(8192, 32)
    expected = (a.double() / b.double()).float()
    input_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(op(input_a, input_b))
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=1)


@pytest.mark.parametrize("op", [ttnn.div_no_nan, ttnn.divide])
def test_div_fp32_exponent_boundaries(device, op):
    limits = torch.finfo(torch.float32)
    values = torch.tensor([limits.tiny, 2.0 * limits.tiny, 0.5, 1.0, 2.0, limits.max / 2, limits.max, 2.0**64])
    a, b = torch.meshgrid(values, values, indexing="ij")
    a, b = a.flatten().repeat(16).reshape(32, 32), b.flatten().repeat(16).reshape(32, 32)
    a[::2], b[::3] = -a[::2], -b[::3]
    expected = (a.double() / b.double()).float()
    # Subnormal results flush to zero on these architectures.
    expected = torch.where(expected.abs() < limits.tiny, 0.0, expected)
    input_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(op(input_a, input_b))
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=1, allow_nonfinite=True)


@pytest.mark.parametrize("op", [ttnn.div_no_nan, ttnn.divide])
def test_div_fp32_special_values(device, op):
    tiny = torch.finfo(torch.float32).tiny
    values = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, tiny, -tiny, tiny / 2, -tiny / 2, 2.0**-149, -(2.0**-149)]
        + [float("inf"), -float("inf"), float("nan"), -float("nan")]
    )
    a, b = torch.meshgrid(values, values, indexing="ij")
    a, b = a.flatten().repeat(4).reshape(32, 32), b.flatten().repeat(4).reshape(32, 32)
    # Subnormal inputs flush to sign-preserving zero. No normal pair here has a subnormal
    # quotient, whose zero sign differs by architecture; exponent_boundaries covers those.
    flush = lambda x: torch.where(x.abs() < tiny, torch.copysign(torch.zeros_like(x), x), x)
    expected = flush(a) / flush(b)
    if op == ttnn.div_no_nan:
        # eqz compares exactly, so subnormal divisors keep division's flushed result.
        expected = torch.where(b == 0, 0.0, expected)
    # SFPU multiplication produces positive zero for exact zero results.
    expected = torch.where(expected == 0, 0.0, expected)
    input_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(op(input_a, input_b))
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    non_nan = ~torch.isnan(expected)
    assert torch.equal(actual[non_nan], expected[non_nan])
    assert torch.equal(torch.signbit(actual[non_nan]), torch.signbit(expected[non_nan]))


@pytest.mark.parametrize("val_a, val_b", [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("approx", [True, False])
def test_div_by_zero(device, val_a, val_b, dtype, approx):
    torch_dtype = getattr(torch, dtype)
    tt_dtype = getattr(ttnn, dtype)

    if val_a == 0.0 and val_b == 0.0 and dtype == "bfloat16":
        pytest.skip("Skipping test for 0/0 on bfloat16")
    if approx and dtype == "bfloat16":
        pytest.skip("Skipping test for fast approximate mode")

    x_torch = torch.tensor([[val_a]], dtype=torch_dtype)
    y_torch = torch.tensor([[val_b]], dtype=torch_dtype)

    golden_fn = ttnn.get_golden_function(ttnn.divide)
    z_torch = golden_fn(x_torch, y_torch)

    x_tt = ttnn.from_torch(x_torch, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    y_tt = ttnn.from_torch(y_torch, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    z_tt_div = ttnn.divide(x_tt, y_tt, fast_and_approximate_mode=approx)
    tt_out = ttnn.to_torch(z_tt_div)

    # Note: torch.equal return false for if both tensors are nan
    # This is why we use assert_with_ulp to test for equality
    assert_with_ulp(expected_result=z_torch, actual_result=tt_out, ulp_threshold=0, allow_nonfinite=True)


@pytest.mark.parametrize("val_a, val_b", [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("approx", [True, False])
def test_divide_inplace_by_zero(device, val_a, val_b, dtype, approx):
    torch_dtype = getattr(torch, dtype)
    tt_dtype = getattr(ttnn, dtype)

    if val_a == 0.0 and val_b == 0.0 and dtype == "bfloat16":
        pytest.skip("Skipping test for 0/0 on bfloat16")
    if approx and dtype == "bfloat16":
        pytest.skip("Skipping test for fast approximate mode")

    x_torch = torch.tensor([[val_a]], dtype=torch_dtype)
    y_torch = torch.tensor([[val_b]], dtype=torch_dtype)

    golden_fn = ttnn.get_golden_function(ttnn.divide)
    z_torch = golden_fn(x_torch, y_torch)

    x_tt_inplace = ttnn.from_torch(x_torch, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    y_tt_inplace = ttnn.from_torch(y_torch, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.divide_(x_tt_inplace, y_tt_inplace, fast_and_approximate_mode=approx)
    tt_out_inplace = ttnn.to_torch(x_tt_inplace)

    assert_with_ulp(expected_result=z_torch, actual_result=tt_out_inplace, ulp_threshold=0, allow_nonfinite=True)


@pytest.mark.parametrize(
    "testing_dtype",
    ["bfloat16", "float32"],
)
def test_remainder_nan(testing_dtype, device):
    torch_dtype = getattr(torch, testing_dtype)
    ttnn_dtype = getattr(ttnn, testing_dtype)
    if testing_dtype == "bfloat16":
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    torch_input_a = torch.tensor([1.0, 0.0, -1.0], dtype=torch_dtype)
    torch_input_b = torch.tensor([0.0, 0.0, 0.0], dtype=torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    golden = golden_function(torch_input_a, torch_input_b, device=device)

    tt_in_a = ttnn.from_torch(
        torch_input_a,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_in_b = ttnn.from_torch(
        torch_input_b,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_result = ttnn.remainder(tt_in_a, tt_in_b)
    output_tensor = ttnn.to_torch(tt_result)

    assert torch.equal(torch.isnan(golden), torch.isnan(output_tensor))


@pytest.mark.parametrize(
    "testing_dtype",
    ["bfloat16", "float32"],
)
def test_remainder_negative_zero(testing_dtype, device):
    torch_dtype = getattr(torch, testing_dtype)
    ttnn_dtype = getattr(ttnn, testing_dtype)

    # remainder(-0.0, b) is zero, not b. SFPSETCC compares the raw bits, so -0.0 (0x80000000) counts
    # as nonzero and passed the sign correction's zero guard. Only b > 0 trips it, since the correction
    # is gated on result and b disagreeing in the sign bit.
    torch_input_a = torch.tensor([-0.0, -0.0, -0.0, -0.0, 0.0, 0.0], dtype=torch_dtype)
    torch_input_b = torch.tensor([2.0, 3.0, 0.5, -3.0, 3.0, -3.0], dtype=torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    golden = golden_function(torch_input_a, torch_input_b, device=device)

    tt_in_a = ttnn.from_torch(
        torch_input_a,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_in_b = ttnn.from_torch(
        torch_input_b,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.to_torch(ttnn.remainder(tt_in_a, tt_in_b))

    assert_equal(golden, output_tensor)


@pytest.mark.parametrize(
    "testing_dtype",
    ["bfloat16", "float32"],
)
def test_remainder_opposite_sign_exact_multiple(testing_dtype, device):
    torch_dtype = getattr(torch, testing_dtype)
    ttnn_dtype = getattr(ttnn, testing_dtype)

    # An exact multiple whose quotient comes out a hair past the integer makes floor() one too low,
    # leaving a raw result of b. The magnitude correction that pulls it back to 0 used to run only
    # when a and b had the same sign. Which pairs hit it depends on the architecture's reciprocal:
    # the first two rows fail on Blackhole, the next four on Wormhole. The last two are not exact
    # multiples: their floor is right and the remainder 2^26 - 1 rounds to the divisor, which must stay.
    torch_input_a = torch.tensor([-245.0, -1.1640625, -300.0, -660.0, 948.0, 450.0, -1.0, 1.0], dtype=torch_dtype)
    torch_input_b = torch.tensor(
        [3.828125, 0.58203125, 1.875, 1.875, -1.8515625, -1.875, 2.0**26, -(2.0**26)], dtype=torch_dtype
    )

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    golden = golden_function(torch_input_a, torch_input_b, device=device)

    tt_in_a = ttnn.from_torch(torch_input_a, dtype=ttnn_dtype, device=device, layout=ttnn.TILE_LAYOUT)
    tt_in_b = ttnn.from_torch(torch_input_b, dtype=ttnn_dtype, device=device, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.to_torch(ttnn.remainder(tt_in_a, tt_in_b))

    assert_equal(golden, output_tensor)

    # The same check over a sweep: every result lies in [0, b) for b > 0 and (b, 0] for b < 0, unless
    # the correctly rounded result is itself b.
    torch.manual_seed(0)
    a = (torch.rand(256, 256) * 2000 - 1000).to(torch_dtype)
    b = (torch.rand(256, 256) * 3.5 + 0.5).to(torch_dtype)
    b = torch.where(torch.rand(256, 256) < 0.5, -b, b)

    tt_a = ttnn.from_torch(a, dtype=ttnn_dtype, device=device, layout=ttnn.TILE_LAYOUT)
    tt_b = ttnn.from_torch(b, dtype=ttnn_dtype, device=device, layout=ttnn.TILE_LAYOUT)
    result = ttnn.to_torch(ttnn.remainder(tt_a, tt_b)).float()

    a, b = a.float(), b.float()
    expected = torch.remainder(a.double(), b.double()).to(torch_dtype).float()
    in_range = (result == 0) | ((torch.sign(result) == torch.sign(b)) & (result.abs() < b.abs()))
    bad = ~(in_range | (result == expected))
    assert not bad.any(), (
        f"{int(bad.sum())} results outside the divisor's range, first: remainder({a[bad][0].item()}, "
        f"{b[bad][0].item()}) = {result[bad][0].item()}, expected {expected[bad][0].item()}"
    )


@pytest.mark.parametrize(
    "testing_dtype",
    ["bfloat16", "float32"],
)
def test_fmod_nan(testing_dtype, device):
    torch_dtype = getattr(torch, testing_dtype)
    ttnn_dtype = getattr(ttnn, testing_dtype)
    if testing_dtype == "bfloat16":
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    torch_input_a = torch.tensor([1.0, 0.0, -1.0], dtype=torch_dtype)
    torch_input_b = torch.tensor([0.0, 0.0, 0.0], dtype=torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.fmod)
    golden = golden_function(torch_input_a, torch_input_b, device=device)

    tt_in_a = ttnn.from_torch(
        torch_input_a,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_in_b = ttnn.from_torch(
        torch_input_b,
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_result = ttnn.fmod(tt_in_a, tt_in_b)
    output_tensor = ttnn.to_torch(tt_result)

    assert torch.equal(torch.isnan(golden), torch.isnan(output_tensor))


def test_optional_output_tensor_remainder(device):
    torch.manual_seed(0)

    torch_input_tensor_a = torch.tensor([[5.0, 7.0, -5.0, -7.0, 3.5, 10.0, 1.5, -1.5, 9.0, 15.0]], dtype=torch.bfloat16)
    torch_input_tensor_b = torch.tensor([[2.0, 4.0, 2.0, 4.0, 2.0, 4.0, 0.5, 0.5, -2.0, -4.0]], dtype=torch.bfloat16)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, layout=ttnn.TILE_LAYOUT, device=device)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    torch_golden = golden_function(torch_input_tensor_a, torch_input_tensor_b, device=device)

    torch_opt_output_tensor = torch.zeros_like(torch_golden)
    optional_output_tensor = ttnn.from_torch(torch_opt_output_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn.remainder(
        input_tensor_a,
        input_tensor_b,
        output_tensor=optional_output_tensor,
    )
    optional_output_tensor = ttnn.to_torch(optional_output_tensor)

    assert_with_ulp(expected_result=torch_golden, actual_result=optional_output_tensor, ulp_threshold=0)


@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_div_output_dtype(device, input_dtype, rounding_mode, output_dtype):
    torch_dtype = torch.bfloat16 if input_dtype == ttnn.bfloat16 else torch.float32
    torch_input_a = torch.tensor([[7.0, -7.0, 6.0, -6.0]], dtype=torch_dtype)
    torch_input_b = torch.full_like(torch_input_a, 2.0)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.div(input_tensor_a, input_tensor_b, rounding_mode=rounding_mode, dtype=output_dtype)

    torch_golden = torch.div(torch_input_a.float(), torch_input_b.float(), rounding_mode=rounding_mode)
    if output_dtype == ttnn.int32:
        torch_golden = torch_golden.to(torch.int32)

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden.float())


@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_int32_output_rounds_before_narrowing(device, rounding_mode):
    # Narrowing the quotient before rounding would truncate toward zero and give floor() the wrong
    # answer for negatives, so the whole negative range has to agree with torch.
    torch_input_a = torch.arange(-64, 64, dtype=torch.float32).reshape(1, 1, 8, 16)
    torch_input_b = torch.full_like(torch_input_a, 3.0)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.div(input_tensor_a, input_tensor_b, rounding_mode=rounding_mode, dtype=ttnn.int32)
    torch_golden = torch.div(torch_input_a, torch_input_b, rounding_mode=rounding_mode).to(torch.int32)

    assert output.dtype == ttnn.int32
    assert torch.equal(ttnn.to_torch(output), torch_golden)


@pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.int32])
def test_div_int32_inputs_output_dtype(device, rounding_mode, output_dtype):
    if rounding_mode is None and output_dtype != ttnn.float32:
        pytest.skip("Integer division with rounding_mode=None only supports a float32 output")

    torch_input_a = torch.tensor([[7, -7, 6, -6]], dtype=torch.int32)
    torch_input_b = torch.full_like(torch_input_a, 2)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.div(input_tensor_a, input_tensor_b, rounding_mode=rounding_mode, dtype=output_dtype)
    torch_golden = torch.div(torch_input_a, torch_input_b, rounding_mode=rounding_mode).float()

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden)


@pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.int32])
def test_div_scalar_output_dtype(device, rounding_mode, output_dtype):
    torch_input = torch.tensor([[7.0, -7.0, 6.0, -6.0]], dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.div(input_tensor, 2.0, rounding_mode=rounding_mode, dtype=output_dtype)

    torch_golden = torch.div(torch_input.float(), 2.0, rounding_mode=rounding_mode)
    if output_dtype == ttnn.int32:
        torch_golden = torch_golden.to(torch.int32)

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden.float())


@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.float32])
def test_div_preallocated_output_rounds_before_narrowing(device, rounding_mode, output_dtype):
    # A preallocated integer output has to reach the same value as dtype=int32, so the quotient
    # cannot be narrowed into it before floor()/trunc() runs.
    torch_input_a = torch.tensor([[7.0, -7.0, 6.0, -6.0]], dtype=torch.bfloat16)
    torch_input_b = torch.full_like(torch_input_a, 2.0)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    torch_dtype = torch.int32 if output_dtype == ttnn.int32 else torch.float32
    preallocated = ttnn.from_torch(
        torch.zeros_like(torch_input_a, dtype=torch_dtype), dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )

    output = ttnn.div(input_tensor_a, input_tensor_b, rounding_mode=rounding_mode, output_tensor=preallocated)

    torch_golden = torch.div(torch_input_a.float(), torch_input_b.float(), rounding_mode=rounding_mode)

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden)
    # the caller's tensor must hold the result, not just the returned handle
    assert torch.equal(ttnn.to_torch(preallocated).float(), torch_golden)


@pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.float32])
def test_div_output_dtype_with_sub_core_grids(device, rounding_mode, output_dtype):
    # The post-rounding typecast has to keep the caller's core restriction.
    torch_input_a = torch.tensor([[7.0, -7.0, 6.0, -6.0]], dtype=torch.bfloat16)
    torch_input_b = torch.full_like(torch_input_a, 2.0)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sub_core_grids = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])

    output = ttnn.div(
        input_tensor_a,
        input_tensor_b,
        rounding_mode=rounding_mode,
        dtype=output_dtype,
        sub_core_grids=sub_core_grids,
    )

    torch_golden = torch.div(torch_input_a.float(), torch_input_b.float(), rounding_mode=rounding_mode)
    if output_dtype == ttnn.int32:
        torch_golden = torch_golden.to(torch.int32).float()

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden)


@pytest.mark.parametrize(
    "dtype_a, dtype_b",
    [
        (ttnn.int32, ttnn.bfloat16),
        (ttnn.bfloat16, ttnn.int32),
        (ttnn.int32, ttnn.float32),
        (ttnn.float32, ttnn.int32),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.float32, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16, ttnn.int32])
def test_div_mixed_input_dtypes_output_dtype(device, dtype_a, dtype_b, rounding_mode, output_dtype):
    # A mismatched 32-bit integer operand is promoted to the floating compute dtype before the
    # divide, so the requested output dtype has to survive that promotion rather than follow it.
    torch_input_a = torch.tensor([[7.0, -7.0, 6.0, -6.0]])
    torch_input_b = torch.full_like(torch_input_a, 2.0)

    def to_device(torch_tensor, dtype):
        torch_dtype = {ttnn.int32: torch.int32, ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}[dtype]
        return ttnn.from_torch(torch_tensor.to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.div(
        to_device(torch_input_a, dtype_a),
        to_device(torch_input_b, dtype_b),
        rounding_mode=rounding_mode,
        dtype=output_dtype,
    )

    torch_golden = torch.div(torch_input_a, torch_input_b, rounding_mode=rounding_mode)
    if output_dtype == ttnn.int32:
        torch_golden = torch_golden.to(torch.int32)

    assert output.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(output).float(), torch_golden.float())


def test_div_int32_rejects_non_float32_output_dtype(device, expect_error):
    torch_input_a = torch.tensor([[7, 6]], dtype=torch.int32)
    torch_input_b = torch.tensor([[2, 3]], dtype=torch.int32)

    input_tensor_a = ttnn.from_torch(torch_input_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "Incorrect output_dtype value for Integer Division"):
        ttnn.div(input_tensor_a, input_tensor_b, dtype=ttnn.int32)


@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("scalar", [2.5, -3.14, 2.0])
@pytest.mark.parametrize("layout, use_sub_core_grids", [(ttnn.TILE_LAYOUT, False), (ttnn.ROW_MAJOR_LAYOUT, True)])
def test_div_int32_float_scalar_promotion(device, rounding_mode, scalar, layout, use_sub_core_grids):
    # Format boundaries: FP32 has 24 significant bits, so +/- (2**24 + 3)
    # rounds on promotion; INT32 endpoints exercise the largest signed magnitudes.
    # The remaining small integers cover exact/inexact quotients and both signs, so
    # the quotient sign does not depend on the scalar's sign.
    # Scalar 2.0 distinguishes Python float promotion from integer dispatch;
    # 2.5 is binary-exact, while -3.14 also exercises FP32 rounding.
    torch_input = torch.tensor(
        [-(2**31), -(2**24 + 3), -1999, -7, -5, 0, 5, 7, 1999, 2**24 + 3, 2**31 - 1], dtype=torch.int32
    )
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=layout, device=device)
    cores = (
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 1))}) if use_sub_core_grids else None
    )
    result = ttnn.div(input_tensor, scalar, rounding_mode=rounding_mode, sub_core_grids=cores)
    expected = torch.div(torch_input.float(), scalar, rounding_mode=rounding_mode)
    assert result.dtype == ttnn.float32
    assert result.layout == layout
    # Match floating division's accuracy contract; rounded small results must be exact.
    actual = ttnn.to_torch(result)
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=1.0)
    if rounding_mode is not None:
        assert torch.equal(actual[2:9], expected[2:9])


@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
def test_div_int32_integer_and_float_scalar_remain_distinct(device, rounding_mode):
    # 2**24 + 3 rounds to 2**24 + 4 in FP32, so dividing by 2 versus 2.0
    # exposes lost integer precision; the negative case also checks floor vs trunc.
    torch_input = torch.tensor([-(2**24 + 3), 2**24 + 3], dtype=torch.int32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    integer_result = ttnn.div(input_tensor, 2, rounding_mode=rounding_mode)
    float_result = ttnn.div(input_tensor, 2.0, rounding_mode=rounding_mode)
    assert integer_result.dtype == ttnn.int32
    assert float_result.dtype == ttnn.float32
    assert torch.equal(ttnn.to_torch(integer_result), torch.div(torch_input, 2, rounding_mode=rounding_mode))
    assert torch.equal(ttnn.to_torch(float_result), torch.div(torch_input.float(), 2.0, rounding_mode=rounding_mode))


@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16, ttnn.int32])
@pytest.mark.parametrize("preallocated", [False, True])
def test_div_int32_float_scalar_promotion_output_dtype(device, rounding_mode, output_dtype, preallocated):
    torch_input = torch.tensor([-7, -5, 0, 5, 7], dtype=torch.int32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = (
        ttnn.from_torch(torch.zeros_like(torch_input), dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        if preallocated
        else None
    )
    result = ttnn.div(input_tensor, 2.0, rounding_mode=rounding_mode, dtype=output_dtype, output_tensor=output_tensor)
    torch_dtype = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16, ttnn.int32: torch.int32}[output_dtype]
    expected = torch.div(torch_input.float(), 2.0, rounding_mode=rounding_mode).to(torch_dtype)
    assert result.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(result), expected)
    if preallocated:
        assert torch.equal(ttnn.to_torch(output_tensor), expected)


@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize(
    "layout, use_sub_core_grids, interleaved_output",
    [
        (ttnn.ROW_MAJOR_LAYOUT, False, True),
        (ttnn.ROW_MAJOR_LAYOUT, True, False),
        (ttnn.TILE_LAYOUT, False, True),
        (ttnn.TILE_LAYOUT, True, False),
    ],
)
@pytest.mark.parametrize(
    "strategy,shape,grid_end",
    [
        pytest.param(ttnn.ShardStrategy.HEIGHT, (128, 32), (3, 0), id="height"),
        pytest.param(ttnn.ShardStrategy.WIDTH, (32, 128), (3, 0), id="width"),
        pytest.param(ttnn.ShardStrategy.BLOCK, (64, 64), (1, 1), id="block"),
    ],
)
def test_div_int32_float_scalar_promotion_sharded(
    device, rounding_mode, layout, use_sub_core_grids, interleaved_output, strategy, shape, grid_end
):
    # HW layout coverage: 4096 elements make four 32x32 tiles/shards. The signed
    # endpoints and +/- (2**24 + 3) separately check INT32 range and FP32 rounding.
    torch_input = (torch.arange(4096, dtype=torch.int32) % 1024 - 512).reshape(1, 1, *shape)
    torch_input.flatten()[:4] = torch.tensor([-(2**31), 2**31 - 1, -(2**24 + 3), 2**24 + 3])
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    memory_config = ttnn.create_sharded_memory_config(
        shape=(32, 32),
        core_grid=cores,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.int32, layout=layout, memory_config=memory_config, device=device
    )
    output_memory_config = ttnn.DRAM_MEMORY_CONFIG if interleaved_output else memory_config
    result = ttnn.div(
        input_tensor,
        2.5,
        rounding_mode=rounding_mode,
        memory_config=output_memory_config,
        sub_core_grids=cores if use_sub_core_grids else None,
    )
    assert result.dtype == ttnn.float32
    assert result.layout == layout
    assert result.memory_config() == output_memory_config
    expected = torch.div(torch_input.float(), 2.5, rounding_mode=rounding_mode)
    assert_with_ulp(expected_result=expected, actual_result=ttnn.to_torch(result), ulp_threshold=1.0)


@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("scalar", [0.0, -0.0, float("inf"), -float("inf"), float("nan")])
def test_div_int32_float_scalar_promotion_nonfinite(device, rounding_mode, scalar):
    torch_input = torch.tensor([-(2**31), -5, 0, 5], dtype=torch.int32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.div(input_tensor, scalar, rounding_mode=rounding_mode)
    fp32_input = ttnn.from_torch(torch_input.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(ttnn.div(fp32_input, scalar, rounding_mode=rounding_mode))
    assert result.dtype == ttnn.float32
    torch.testing.assert_close(ttnn.to_torch(result), expected, rtol=0, atol=0, equal_nan=True)
    golden = torch.div(torch_input.float(), scalar, rounding_mode=rounding_mode)
    # PyTorch's floor division by infinity differs from flooring the quotient;
    # the comparison against native FP32 above covers that existing behavior.
    if abs(scalar) != float("inf") or rounding_mode != "floor":
        torch.testing.assert_close(ttnn.to_torch(result), golden, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
def test_div_int32_float_scalar_promotion_fast_mode(device, rounding_mode):
    torch_input = torch.tensor([-(2**31), -5, 0, 5], dtype=torch.int32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.div(input_tensor, 2.5, rounding_mode=rounding_mode, fast_and_approximate_mode=True)
    assert result.dtype == ttnn.float32
    expected = torch.div(torch_input.float(), 2.5, rounding_mode=rounding_mode)
    assert_with_ulp(expected_result=expected, actual_result=ttnn.to_torch(result), ulp_threshold=1.0)


def test_div_int32_float_scalar_promotion_output_guards(device, expect_error):
    torch_input = torch.tensor([-7, 7], dtype=torch.int32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))})
    with expect_error(
        RuntimeError, "Division output typecast on a restricted grid requires a tiled interleaved tensor"
    ):
        ttnn.div(input_tensor, 2.0, rounding_mode="floor", dtype=ttnn.int32, sub_core_grids=cores)
    output_tensor = ttnn.from_torch(
        torch_input.float(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "Optional output tensor with Row Major input is not supported"):
        ttnn.div(input_tensor, 2.0, output_tensor=output_tensor)


@pytest.mark.parametrize("shape", [(1, 1, 32, 32)])
@pytest.mark.parametrize("value", [0.0, 2.0], ids=["zero_divisor", "nonzero_divisor"])
@pytest.mark.parametrize(
    "requested_memcfg, expected_memcfg",
    (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (None, ttnn.L1_MEMORY_CONFIG),
    ),
    ids=["explicit_DRAM", "unset_follows_input"],
)
def test_div_no_nan_scalar_honours_memory_config(device, shape, value, requested_memcfg, expected_memcfg):
    """The scalar div_no_nan overload must return in the requested memory config.

    Both returns dropped it: `zeros_like(input_a)` on the zero-divisor branch and
    `multiply(input_a, 1/value)` on the other, with `output_mem_config` commented out in
    the signature. Both branches are covered because they are separate return statements.

    The unset case is covered too, and separately per branch: the two reach their default
    through different machinery — `zeros_like` via `fill`'s fast path, `multiply` via the
    binary op's own `value_or(input_a.memory_config())` — so a divergence between them
    would not show up in the explicit-request case alone.

    The input is placed in L1 with DRAM requested; with matching configs the inherited
    and requested values coincide and the defect is invisible.
    """
    torch.manual_seed(0)
    torch_input = torch.rand(shape, dtype=torch.bfloat16) + 1.0
    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )

    output = (
        ttnn.div_no_nan(input_tensor, value)
        if requested_memcfg is None
        else ttnn.div_no_nan(input_tensor, value, memory_config=requested_memcfg)
    )

    assert (
        output.memory_config() == expected_memcfg
    ), f"divisor {value}, requested {requested_memcfg}: expected {expected_memcfg} but landed in {output.memory_config()}"


# The unary-scalar fmod kernel truncates |x| * (1/s) to get the quotient. When 1/s rounds up,
# that product can land on (or just past) an integer, so the truncated quotient comes out one
# too high and |x| - quotient * s goes negative; the sign is then overwritten by copysgn and a
# remainder that should be just under s is reported as ~0 instead. The guard that was meant to
# catch this compared the truncated value against the same rounded product it was derived from,
# which cannot be greater, so it never fired.
#
# The trigger is inputs one ULP below an exact multiple of the divisor. They are sparse, so a
# PCC or allclose comparison over a whole tile of random values does not see them; the existing
# scalar sweeps also draw from [-100, 100], where the quotient is too small to hit the rounding.
#
# Partially addresses #51441.
@pytest.mark.parametrize("scalar", [3.0, 7.0, 1.5, -3.0])
def test_fmod_scalar_just_below_exact_multiple_fp32(scalar, device):
    n = torch.arange(1, 4097, dtype=torch.float64)
    exact_multiples = (n * scalar).to(torch.float32)
    torch_input_tensor = torch.nextafter(exact_multiples, torch.zeros_like(exact_multiples))

    golden_function = ttnn.get_golden_function(ttnn.fmod)
    torch_output_tensor = golden_function(torch_input_tensor, scalar, device=device)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.float32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.to_torch(ttnn.fmod(input_tensor, scalar))

    # fmod is exact in binary floating point: every result is representable in the input format,
    # so the correct output is the golden value itself, not an approximation of it.
    assert torch.allclose(output_tensor, torch_output_tensor, atol=1e-3, rtol=0)
    # The defining contract, stated separately: the magnitude of the result is below the modulus.
    assert torch.all(output_tensor.abs() < abs(scalar))


def block_float_tolerance(expected, mantissa_bits):
    width = expected.shape[-1]
    blocks = torch.nn.functional.pad(expected, (0, -width % 16)).unflatten(-1, (-1, 16))
    block_exp = torch.floor(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)))
    return 2 * torch.pow(2.0, block_exp - (mantissa_bits - 1)).expand_as(blocks).flatten(-2)[..., :width]


@pytest.mark.parametrize(
    "shape", [(1, 1, 40, 72), (1, 1, 33, 65), (2, 1, 64, 100), (1, 1, 64, 96), (1, 1, 33, 64), (1, 1, 40, 48)]
)
@pytest.mark.parametrize("dtype, mantissa_bits", [(ttnn.bfloat8_b, 7), (ttnn.bfloat4_b, 3)])
def test_div_block_float_unaligned_width(device, shape, dtype, mantissa_bits):
    torch.manual_seed(0)
    a = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.rand(shape) + 0.5, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(a) / ttnn.to_torch(b)

    output = ttnn.to_torch(ttnn.divide(a, b, dtype=dtype))

    assert torch.all((output - expected).abs() <= block_float_tolerance(expected, mantissa_bits))


@pytest.mark.parametrize(
    "b_shape, input_dtype, mode",
    [
        ((1, 1, 1, 72), ttnn.bfloat8_b, "dtype"),
        ((1, 1, 40, 1), ttnn.bfloat8_b, "dtype"),
        ((1, 1, 40, 72), ttnn.bfloat16, "dtype"),
        ((1, 1, 40, 72), ttnn.float32, "dtype"),
        ((1, 1, 40, 72), ttnn.bfloat8_b, "output_tensor"),
        ((1, 1, 40, 72), ttnn.bfloat8_b, "inplace"),
        ((1, 1, 40, 72), ttnn.bfloat8_b, "scalar_lhs"),
    ],
)
def test_div_block_float_unaligned_width_variants(device, b_shape, input_dtype, mode):
    torch.manual_seed(0)
    a_shape = (1, 1, 40, 72)
    a = ttnn.from_torch(torch.randn(a_shape), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.rand(b_shape) + 0.5, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(a) / ttnn.to_torch(b)

    if mode == "scalar_lhs":
        expected = 2.0 / ttnn.to_torch(b)
        output = ttnn.divide(2.0, b, dtype=ttnn.bfloat8_b)
    elif mode == "dtype":
        output = ttnn.divide(a, b, dtype=ttnn.bfloat8_b)
    elif mode == "output_tensor":
        output = ttnn.from_torch(torch.zeros(a_shape), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.divide(a, b, output_tensor=output)
    else:
        ttnn.divide_(a, b)
        output = a

    assert torch.all((ttnn.to_torch(output) - expected).abs() <= block_float_tolerance(expected, 7))


@pytest.mark.parametrize(
    "value, input_val",
    [
        (5.0, 5.0),
        (10.0, 10.0),
        (28.0, 28.0),
        (100.0, 100.0),
        (-15.0, -15.0),
        (28.0, 14.0),
        (1000.0, 5.0),
    ],
)
@pytest.mark.parametrize("round_mode", ["floor", "trunc"])
@pytest.mark.parametrize("dtype", [ttnn.DataType.FLOAT32, ttnn.DataType.BFLOAT16])
def test_rdiv_exactly_divisible(device, value, input_val, round_mode, dtype):
    torch_dtype = torch.float32 if dtype == ttnn.DataType.FLOAT32 else torch.bfloat16
    input_torch = torch.tensor([[input_val]], dtype=torch_dtype)
    input_tt = ttnn.from_torch(input_torch, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tt = ttnn.rdiv(input_tt, value=value, round_mode=round_mode)
    output_torch = ttnn.to_torch(output_tt)
    expected = torch.tensor([[value / input_val]], dtype=torch_dtype)

    if dtype == ttnn.DataType.FLOAT32 or abs(value / input_val) < 100:
        assert torch.equal(output_torch, expected)
    else:
        assert_with_ulp(expected_result=expected, actual_result=output_torch, ulp_threshold=1)


RDIV_FULL_RANGES = [
    (-1000.0, 1000.0),
    (-1e5, 1e5),
    (-1e10, 1e10),
    (-1e-5, 1e-5),
    (-1e-10, 1e-10),
    (0.001, 100.0),
    (-100.0, -0.001),
    (1e-35, 1e-30),
    (1e30, 1e35),
]


@pytest.mark.parametrize("round_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("scalar_val", [1.0, 5.0, 28.0, 100.0, -15.0, 0.125, 1e4])
def test_rdiv_fp32_full_range(device, round_mode, scalar_val):
    torch.manual_seed(42)
    test_shape = torch.Size([1, 2, 32, 128])
    torch_input = create_full_range_tensor(test_shape, torch.float32, RDIV_FULL_RANGES)

    torch_input = torch.where(torch_input == 0, torch.tensor(1.0, dtype=torch.float32), torch_input)

    input_tt = ttnn.from_torch(
        torch_input,
        dtype=ttnn.DataType.FLOAT32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if round_mode is None:
        torch_golden = scalar_val / torch_input
        output_tt = ttnn.rdiv(input_tt, value=scalar_val)
    elif round_mode == "floor":
        torch_golden = torch.div(
            torch.full_like(torch_input, scalar_val),
            torch_input,
            rounding_mode="floor",
        )
        output_tt = ttnn.rdiv(input_tt, value=scalar_val, round_mode="floor")
    elif round_mode == "trunc":
        torch_golden = torch.div(
            torch.full_like(torch_input, scalar_val),
            torch_input,
            rounding_mode="trunc",
        )
        output_tt = ttnn.rdiv(input_tt, value=scalar_val, round_mode="trunc")

    output_torch = ttnn.to_torch(output_tt)
    assert_with_ulp(
        expected_result=torch_golden,
        actual_result=output_torch,
        ulp_threshold=1,
        allow_nonfinite=True,
    )


@pytest.mark.parametrize("round_mode", [None, "floor", "trunc"])
@pytest.mark.parametrize("scalar_val", [24.0, -24.0])
def test_rdiv_exact_integer_multiples(device, round_mode, scalar_val):
    ks = [-6, -4, -3, -2, -1, 1, 2, 3, 4, 6]
    base_inputs = torch.tensor([scalar_val / k for k in ks], dtype=torch.float32)
    repeats = (128 // len(base_inputs)) + 1
    torch_input = base_inputs.repeat(1, 2, 32, repeats)[:, :, :32, :128]

    input_tt = ttnn.from_torch(
        torch_input,
        dtype=ttnn.DataType.FLOAT32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if round_mode is None:
        torch_golden = scalar_val / torch_input
        output_tt = ttnn.rdiv(input_tt, value=scalar_val)
    elif round_mode == "floor":
        torch_golden = torch.div(
            torch.full_like(torch_input, scalar_val),
            torch_input,
            rounding_mode="floor",
        )
        output_tt = ttnn.rdiv(input_tt, value=scalar_val, round_mode="floor")
    else:
        torch_golden = torch.div(
            torch.full_like(torch_input, scalar_val),
            torch_input,
            rounding_mode="trunc",
        )
        output_tt = ttnn.rdiv(input_tt, value=scalar_val, round_mode="trunc")

    output_torch = ttnn.to_torch(output_tt)
    assert_with_ulp(
        expected_result=torch_golden,
        actual_result=output_torch,
        ulp_threshold=1,
        allow_nonfinite=True,
    )


def test_rdiv_trunc_just_below_integer(device):
    just_above_one = torch.nextafter(
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(2.0, dtype=torch.float32),
    )
    torch_input = just_above_one.repeat(1, 1, 32, 32)
    input_tt = ttnn.from_torch(
        torch_input,
        dtype=ttnn.DataType.FLOAT32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    torch_golden = torch.div(
        torch.full_like(torch_input, 3.0),
        torch_input,
        rounding_mode="trunc",
    )
    output_tt = ttnn.rdiv(input_tt, value=3.0, round_mode="trunc")
    output_torch = ttnn.to_torch(output_tt)
    assert torch.equal(output_torch, torch_golden)
