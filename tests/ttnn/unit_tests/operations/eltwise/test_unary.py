# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

pytestmark = pytest.mark.use_module_device

import torch

import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal, assert_with_ulp, assert_allclose
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import (
    data_gen_with_range_dtype,
)
from tt_py_test_utils_common.utility_functions import torch_random, is_wormhole_b0, is_blackhole


def create_full_range_tensor(input_shapes, dtype):
    num_elements = torch.prod(torch.tensor(input_shapes)).item()

    large_negatives = torch.linspace(-3.3e38, -1e30, steps=num_elements // 5, dtype=dtype)
    medium_negatives = torch.linspace(-1e5, -1e-3, steps=num_elements // 5, dtype=dtype)
    near_zero = torch.linspace(-1e-5, 1e-5, steps=num_elements // 5, dtype=dtype)
    medium_positives = torch.linspace(1e-3, 1e5, steps=num_elements // 5, dtype=dtype)
    large_positives = torch.linspace(1e30, 3.3e38, steps=num_elements // 5, dtype=dtype)

    in_data = torch.cat([large_negatives, medium_negatives, near_zero, medium_positives, large_positives])

    corner_cases = torch.tensor([0.0], dtype=dtype)
    in_data = torch.cat([in_data, corner_cases])

    in_data = in_data[:num_elements]
    if in_data.numel() < num_elements:  # add some random noise to the tensor to make it full range
        in_data = torch.cat([in_data, torch.randn(num_elements - in_data.numel(), dtype=dtype)])
    in_data = in_data.reshape(input_shapes)

    return in_data


def run_unary_test(
    device, h, w, ttnn_function, layout=ttnn.TILE_LAYOUT, ulp=2, allow_nonfinite=False, pcc_check=False, pcc=0.9999
):
    """Run a single-input unary op on a random bf16 tensor in [0, 1) and assert vs the torch golden.

    Default ``ulp=2`` covers kernels with up to ~1 ULP error plus the additional ULP that bf16
    round-to-nearest of intermediate values can introduce. Callers override ``ulp`` when the kernel
    has a different expected error, or set ``pcc_check=True`` with an op-specific ``pcc`` when ULP
    is not the appropriate tolerance.
    """
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    output_tensor = ttnn_function(input_tensor)
    assert output_tensor.layout == layout, f"Output layout {output_tensor.layout} should match input layout {layout}"
    output_tensor = ttnn.to_torch(output_tensor)

    if pcc_check:
        assert_with_pcc(torch_output_tensor, output_tensor, pcc)
    else:
        assert_with_ulp(
            expected_result=torch_output_tensor,
            actual_result=output_tensor,
            ulp_threshold=ulp,
            allow_nonfinite=allow_nonfinite,
        )


def run_unary_with_approx_mode_test(
    device, h, w, ttnn_function, vector_mode, approx_mode, layout=ttnn.TILE_LAYOUT, ulp=2, approx_pcc=0.999
):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    output_tensor = ttnn_function(input_tensor, vector_mode=vector_mode, fast_and_approximate_mode=approx_mode)
    assert output_tensor.layout == layout, f"Output layout {output_tensor.layout} should match input layout {layout}"
    output_tensor = ttnn.to_torch(output_tensor)

    if approx_mode:
        # Fast-approximate path has a wider expected error than the ULP ≤ 5 cap; verify with PCC instead.
        assert_with_pcc(torch_output_tensor, output_tensor, approx_pcc)
    else:
        assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=ulp)


def run_unary_test_fixed(
    device, h, w, fill_value, ttnn_function, layout=ttnn.TILE_LAYOUT, ulp=2, allow_nonfinite=False
):
    torch.manual_seed(0)

    torch_input_tensor = torch.full((h, w), fill_value, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    output_tensor = ttnn_function(input_tensor)
    assert output_tensor.layout == layout, f"Output layout {output_tensor.layout} should match input layout {layout}"
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(
        expected_result=torch_output_tensor,
        actual_result=output_tensor,
        ulp_threshold=ulp,
        allow_nonfinite=allow_nonfinite,
    )


def run_identity_test(device, h, w, data_type):
    torch.manual_seed(0)
    ttnn_function = ttnn.identity
    if data_type == ttnn.uint8:
        # init value
        torch_input_tensor = torch.randint(0, 245, (1, 1, h, w), dtype=torch.uint8)
        bias = 10

        # run torch
        torch_input_tensor = torch_input_tensor + bias
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)
    elif data_type == ttnn.uint16:
        # init value
        torch_input_tensor = torch.randint(0, 60000, (1, 1, h, w), dtype=torch.uint16)
        bias = 2000

        # run torch
        torch_input_tensor = torch_input_tensor + bias
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)

    elif data_type == ttnn.uint32:
        # init value
        torch_input_tensor = torch.randint(0, 2047483648, (1, 1, h, w), dtype=torch.int32)
        bias = 2000

        # run torch
        torch_input_tensor = torch_input_tensor + bias
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)

    elif data_type == ttnn.int32:
        # init value
        torch_input_tensor = torch.randint(-2047483648, 2047483648, (1, 1, h, w), dtype=torch.int32)
        bias = 2000

        # run torch
        torch_input_tensor = torch_input_tensor + bias
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)

    elif data_type == ttnn.bfloat16:
        # init value
        torch_input_tensor = torch.rand((1, 1, h, w), dtype=torch.bfloat16)

        # run torch
        torch_input_tensor = torch_input_tensor
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)

    else:
        # init value
        torch_input_tensor = torch.rand((1, 1, h, w))

        # run torch
        torch_input_tensor = torch_input_tensor
        golden_function = ttnn.get_golden_function(ttnn_function)
        torch_output_tensor = golden_function(torch_input_tensor)

        # run tt
        input_tensor = ttnn.from_torch(torch_input_tensor, data_type, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.identity(input_tensor)
        output_tensor = ttnn.to_torch(output_tensor)

        # compare result
        assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint8, ttnn.uint32, ttnn.int32, ttnn.float32])
def test_fp32_uint32(device, h, w, dtype):
    run_identity_test(device, h, w, dtype)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_relu(device, h, w, layout):
    run_unary_test(device, h, w, ttnn.relu, layout=layout, ulp=0)


def create_banded_range_tensor(input_shape, value_ranges, dtype=torch.uint32):
    num_elements = torch.prod(torch.tensor(input_shape)).item()
    per_range = num_elements // len(value_ranges)
    remainder = num_elements % len(value_ranges)

    segments = []
    for i, (low, high) in enumerate(value_ranges):
        n = per_range + (1 if i < remainder else 0)
        segments.append(torch.linspace(low, high, steps=n, dtype=torch.float64))
    return torch.cat(segments).to(dtype).reshape(input_shape)


# Shared banded coverage of the full uint32 range, used by the relu-family tests.
UINT32_BANDED_RANGES = [
    (0, 300),
    (300, 1000),
    (1000, 1e4),
    (1e4, 1e5),
    (1e5, 1e6),
    (1e6, 1e7),
    (1e7, 1e8),
    (1e8, 1e9),
    (1e9, 2147483647),
    (2147483648, 4294967295),
]


# Shared banded coverage of the full int32 range, used by the relu-family tests.
INT32_BANDED_RANGES = [
    (-2147483648, -1e9),
    (-1e9, -1e7),
    (-1e7, -1e5),
    (-1e5, -300),
    (-300, 0),
    (0, 300),
    (300, 1e5),
    (1e5, 1e7),
    (1e7, 1e9),
    (1e9, 2147483647),
]


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
def test_relu_uint32_full_range(device, input_shapes, value_ranges):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.relu)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), device=device).to(torch.uint32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu(input_tensor), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("dtype,bit_width", [(torch.uint16, 16), (torch.uint32, 32)])
def test_reglu_golden_restores_native_unsigned_width(dtype, bit_width):
    maximum = 2**bit_width - 1
    input_tensor = torch.tensor([[maximum, maximum, 2, 3]], dtype=torch.int64).to(dtype)
    golden_function = ttnn.get_golden_function(ttnn.reglu)

    output = golden_function(input_tensor)

    expected = torch.tensor(
        [[(maximum * 2) % (2**bit_width), (maximum * 3) % (2**bit_width)]], dtype=torch.int64
    ).to(dtype)
    assert output.dtype == dtype
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    "operation_kwargs,should_skip",
    [
        ({"variant": ttnn.GeluVariant.Accurate}, False),
        ({"variant": ttnn.GeluVariant.Tanh}, False),
        ({"variant": ttnn.GeluVariant.FastLut}, True),
        ({"fast_and_approximate_mode": True}, True),
    ],
)
def test_gelu_golden_skips_only_device_specific_fast_variants(operation_kwargs, should_skip):
    from ttnn.operations.unary import _preprocess_gelu_golden_inputs

    golden_args, golden_kwargs = _preprocess_gelu_golden_inputs((torch.tensor([0.5]),), operation_kwargs)
    output = ttnn.get_golden_function(ttnn.gelu)(*golden_args, **golden_kwargs)

    assert (output is None) == should_skip


def test_relu_reglu_uint32_edge_cases(device):
    values = [0, 1, 35, 41, 600, 2147483647, 2147483648, 4294967295]
    torch_input_tensor = torch.tensor([values], dtype=torch.int64).to(torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.relu)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), device=device).to(torch.uint32)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, device=device, layout=ttnn.TILE_LAYOUT)

    relu_out = ttnn.to_torch(ttnn.relu(input_tensor), dtype=torch.uint32)
    assert torch.equal(relu_out, torch_output_tensor)

    chain_out = ttnn.to_torch(
        ttnn.unary_chain(input_tensor, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]), dtype=torch.uint32
    )

    assert torch.equal(chain_out, torch_output_tensor)

    multiplier = torch.ones((1, 1, 32, 32), dtype=torch.int64).to(torch.uint32)
    gate_values = [0, 1, 600, 2147483647, 2147483648, 4294967295]
    gate = torch.tensor((gate_values * 171)[: 32 * 32], dtype=torch.int64).to(torch.uint32).reshape(1, 1, 32, 32)
    torch_reglu_input = torch.cat([multiplier, gate], dim=-1)

    reglu_golden = ttnn.get_golden_function(ttnn.reglu)
    torch_reglu_output = reglu_golden(torch_reglu_input.to(torch.int64), -1).to(torch.uint32)

    reglu_input = ttnn.from_torch(torch_reglu_input, dtype=ttnn.uint32, device=device, layout=ttnn.TILE_LAYOUT)
    reglu_out = ttnn.to_torch(ttnn.reglu(reglu_input, -1), dtype=torch.uint32)

    assert torch.equal(reglu_out, torch_reglu_output)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
def test_reglu_uint32_full_range(device, input_shapes, value_ranges):
    gate = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)
    multiplier = (gate.to(torch.int64) // 2).to(torch.uint32)
    torch_reglu_input = torch.cat([multiplier, gate], dim=-1)

    reglu_golden = ttnn.get_golden_function(ttnn.reglu)
    torch_reglu_output = (reglu_golden(torch_reglu_input.to(torch.int64), -1) % (2**32)).to(torch.uint32)

    reglu_input = ttnn.from_torch(
        torch_reglu_input,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    reglu_out = ttnn.to_torch(ttnn.reglu(reglu_input, -1), dtype=torch.uint32)

    assert torch.equal(reglu_out, torch_reglu_output)


def test_reglu_uint16_full_range(device):
    gate = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)
    multiplier = (gate.to(torch.int64) // 2).to(torch.uint16)
    torch_reglu_input = torch.cat([multiplier, gate], dim=-1)

    reglu_golden = ttnn.get_golden_function(ttnn.reglu)
    torch_reglu_output = (reglu_golden(torch_reglu_input.to(torch.int64), -1) % (2**16)).to(torch.uint16)

    reglu_input = ttnn.from_torch(
        torch_reglu_input,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    reglu_out = ttnn.to_torch(ttnn.reglu(reglu_input, -1), dtype=torch.uint16)

    assert torch.equal(reglu_out, torch_reglu_output)


def test_relu_uint8_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 32, 32), [(0, 255)], dtype=torch.uint8)

    golden_function = ttnn.get_golden_function(ttnn.relu)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), device=device).to(torch.uint8)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu(input_tensor), dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


def test_relu_uint16_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)

    golden_function = ttnn.get_golden_function(ttnn.relu)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), device=device).to(torch.uint16)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu(input_tensor), dtype=torch.uint16)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_silu(device, h, w, layout):
    run_unary_test(device, h, w, ttnn.silu, layout=layout)


def test_log_edge_cases(device):
    in_data = torch.tensor(
        [-10.0, -0.0, 0.0, -float("inf"), +float("inf"), +float("nan"), -float("nan")], dtype=torch.float32
    )
    input_tensor = ttnn.from_torch(in_data, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.log(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.log)
    golden_tensor = golden_function(in_data, device=device)
    assert torch.allclose(ttnn.to_torch(output_tensor), golden_tensor, equal_nan=True)


def test_log2_exact_powers_of_two(device):
    """log2 of an exact power of two must return the exponent exactly.

    The base change used to be applied to the finished natural-log sum, which also
    scaled the exponent contribution by ln(2) * (1/ln(2)).  That product does not round
    to exactly 1 in float, so 46 of the 254 representable exponents came back an ULP
    low, e.g. log2(2**-125) returned -124.99999237.
    """
    exponents = list(range(-126, 128))
    in_data = torch.tensor([2.0**k for k in exponents], dtype=torch.float32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.to_torch(ttnn.log2(input_tensor)).flatten()[: len(exponents)]
    expected = torch.tensor(exponents, dtype=torch.float32)

    mismatched = [
        (exponents[i], float(output_tensor[i])) for i in range(len(exponents)) if output_tensor[i] != expected[i]
    ]
    assert not mismatched, f"log2(2**k) != k for {len(mismatched)} exponents, first few: {mismatched[:5]}"


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([5, 3, 145, 72])),
        (torch.Size([4, 9, 52, 182])),
    ),
)
@pytest.mark.parametrize(
    "log_function, torch_dtype, ttnn_dtype, low_range, high_range",
    [
        # for negative input values torch output is nan
        # for ttnn bfloat8_b due to shared exponent inf/nan values will result in incorrect results due to flushing
        (ttnn.log, torch.bfloat16, ttnn.bfloat8_b, 1, 100),
        # Hence ignoring the negative input for bfloat8_b
        (ttnn.log2, torch.bfloat16, ttnn.bfloat8_b, 1, 100),
        (ttnn.log10, torch.bfloat16, ttnn.bfloat8_b, 1, 100),
        # for ttnn bfloat16 nan is packed as inf (doesn't match with torch behavior).
        # hence ignoring the negative input for bfloat16 as well
        (ttnn.log, torch.bfloat16, ttnn.bfloat16, 1, 100),
        (ttnn.log2, torch.bfloat16, ttnn.bfloat16, 1, 100),
        (ttnn.log10, torch.bfloat16, ttnn.bfloat16, 1, 100),
        # TODO: add float32 once https://github.com/tenstorrent/tt-metal/pull/26675 is merged
    ],
)
@pytest.mark.parametrize(
    "data_seed",
    [4171614],
)
# Related to issue 8634 for log based functions with different dtypes
def test_unary_log_operations_ttnn(
    input_shapes, log_function, torch_dtype, ttnn_dtype, low_range, high_range, data_seed, device
):
    """Test logarithm functions (log, log2, log10)"""
    torch.manual_seed(data_seed)
    in_data = torch.Tensor(size=input_shapes).uniform_(low_range, high_range).to(torch_dtype)

    input_tensor = ttnn.from_torch(
        in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output_tensor = log_function(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    golden_function = ttnn.get_golden_function(log_function)
    # for bfloat8_b precision
    input_torch_converted = ttnn.to_torch(input_tensor)
    golden_tensor = golden_function(input_torch_converted, device=device)
    tt_result = ttnn.to_torch(output_tensor)

    if ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(tt_result, golden_tensor, pcc=0.99)
        assert torch.allclose(tt_result, golden_tensor, rtol=4e-2, atol=4e-2)
    else:
        assert_with_ulp(expected_result=golden_tensor, actual_result=tt_result, ulp_threshold=2)


@pytest.mark.parametrize(
    "log_function",
    [ttnn.log, ttnn.log2, ttnn.log10],
    ids=["log", "log2", "log10"],
)
def test_unary_log_subnormal_fast_mode(device, log_function):
    # A positive float32 subnormal must give -inf in fast mode, as it does in
    # accurate mode: the kernel flushes subnormals to +0.0 before reading the
    # exponent. The fast path used to skip that flush, so the exponent field (0)
    # was decremented and wrapped to 255 on top of a non-zero mantissa, which is
    # a NaN pattern, and that NaN was then multiplied into the result.
    # float32 only. A bfloat16 subnormal reaches the kernel with its exponent-0
    # pattern intact, and the unfixed fast path mishandles it just the same, but
    # on Wormhole the NaN its SFPMAD produces for a positive subnormal carries the
    # product's sign (0xff800001 on the float32 rows), and convert<vFloat16b>
    # (SFPSTOCHRND) in calculate_log turns a NaN into the infinity of its sign, so
    # the bfloat16 row reads -inf and passes with or without the fix. (Blackhole's
    # SFPMAD returns the canonical +NaN, so there a bfloat16 row would fail, but
    # the test has to detect the bug on both.) -0.0 is covered for both dtypes by
    # test_log_signed_zero. 1e-40 and 2**-130 are both float32 subnormals.
    x_torch = torch.tensor([[1e-40, 2.0**-130, 1.0]], dtype=torch.float32)
    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    accurate = ttnn.to_torch(log_function(x_tt, fast_and_approximate_mode=False))
    fast = ttnn.to_torch(log_function(x_tt, fast_and_approximate_mode=True))
    fast_sub, accurate_sub = fast[0, :2], accurate[0, :2]

    assert torch.isneginf(fast_sub).all(), (
        f"fast {log_function.__name__} of a positive subnormal returned {fast_sub.tolist()!r}, expected -inf; "
        f"accurate mode returned {accurate_sub.tolist()!r}. The subnormal flush in "
        "calculate_log_body must run in fast mode too."
    )
    assert torch.equal(fast_sub, accurate_sub), (
        f"fast {log_function.__name__} of a positive subnormal returned {fast_sub.tolist()!r}, "
        f"accurate mode returned {accurate_sub.tolist()!r}."
    )
    assert fast[0, 2].item() == 0.0, f"fast {log_function.__name__}(1.0) returned {fast[0, 2].item()!r}, expected 0.0."


@pytest.mark.parametrize("h", [0])
@pytest.mark.parametrize("w", [1])
def test_01_volume_sin(device, h, w):
    run_unary_test(device, h, w, ttnn.sin)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("h", [2048 * 128])
@pytest.mark.parametrize("w", [32])
@pytest.mark.parametrize("approx_mode", [True, False])
@pytest.mark.parametrize("vector_mode", [4])
def test_sigmoid(device, h, w, vector_mode, approx_mode, layout):
    class sigmoid_wrap:
        def __init__(self):
            self.golden_function = ttnn.sigmoid.golden_function

        def __call__(self, input_tensor, vector_mode, fast_and_approximate_mode):
            return ttnn.sigmoid(
                input_tensor,
                vector_mode=vector_mode,
                mode=ttnn.SigmoidMode.FastApproximate if fast_and_approximate_mode else ttnn.SigmoidMode.Accurate,
            )

    run_unary_with_approx_mode_test(
        device, h, w, sigmoid_wrap(), vector_mode=vector_mode, approx_mode=approx_mode, layout=layout, ulp=1
    )


def run_unary_test_range(device, h, w, ttnn_function, layout=ttnn.TILE_LAYOUT, ulp=2):
    torch.manual_seed(0)
    low = -100
    high = 100

    torch_input_tensor = torch_random((h, w), low, high, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    output_tensor = ttnn_function(input_tensor)
    # Verify output layout matches input layout
    assert output_tensor.layout == layout, f"Output layout {output_tensor.layout} should match input layout {layout}"
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=ulp)


def run_unary_test_with_float(device, h, w, scalar, ttnn_function, layout=ttnn.TILE_LAYOUT, ulp=2):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor, scalar, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device)
    output_tensor = ttnn_function(input_tensor, scalar)
    # Verify output layout matches input layout
    assert output_tensor.layout == layout, f"Output layout {output_tensor.layout} should match input layout {layout}"
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=ulp)


def run_unary_test_with_float_remainder(device, h, w, scalar, ttnn_function, ulp=2):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn.remainder)
    torch_output_tensor = golden_function(torch_input_tensor, scalar, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn_function(input_tensor, scalar)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=ulp)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [INT32_BANDED_RANGES])
@pytest.mark.parametrize("upper_limit", [-(2**31), -(2**30), -7, 0, 7, 1000, 2**24 + 1, 2**30, 2147483647])
def test_relu_max_int32_full_range(device, input_shapes, value_ranges, upper_limit):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.int32)

    golden_function = ttnn.get_golden_function(ttnn.relu_max)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), upper_limit).to(torch.int32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_max(input_tensor, upper_limit), dtype=torch.int32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [INT32_BANDED_RANGES])
@pytest.mark.parametrize("lower_limit", [-(2**31), -(2**30), -7, 0, 7, 1000, 2**24 + 1, 2**30, 2147483647])
def test_relu_min_int32_full_range(device, input_shapes, value_ranges, lower_limit):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.int32)

    golden_function = ttnn.get_golden_function(ttnn.relu_min)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), lower_limit).to(torch.int32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_min(input_tensor, lower_limit), dtype=torch.int32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize(
    "op, limit, values",
    [
        (ttnn.relu_max, 2**24 + 1, [2**24, 2**24 + 1, 2**24 + 2, 2**26, -5]),
        (ttnn.relu_max, 2**31 - 1, [2**31 - 3, 2**31 - 2, 2**31 - 1, 0, -5]),
        (ttnn.relu_min, 2**24 + 1, [2**24, 2**24 + 1, 2**24 + 2, -100, 2**26]),
        (ttnn.relu_min, 2**31 - 1, [2**31 - 3, 2**31 - 2, 2**31 - 1, -(2**31), 0]),
    ],
)
def test_relu_min_max_int32_edge_cases(device, op, limit, values):
    n = 32 * 32
    filled = (values * (n // len(values) + 1))[:n]
    torch_input_tensor = torch.tensor(filled, dtype=torch.int32).reshape(1, 1, 32, 32)

    golden_function = ttnn.get_golden_function(op)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), limit).to(torch.int32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(op(input_tensor, limit), dtype=torch.int32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [INT32_BANDED_RANGES])
def test_relu6_int32_full_range(device, input_shapes, value_ranges):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.int32)

    # torch.nn.functional.relu6 (the ttnn.relu6 golden) has no integer kernel; relu6 clamps to
    # [0, 6], so compute the golden manually
    torch_output_tensor = torch.clamp(torch_input_tensor, min=0, max=6)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu6(input_tensor), dtype=torch.int32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
@pytest.mark.parametrize("upper_limit", [6, 100, 2**24 + 1, 2**31, 2**32 - 1])
def test_relu_max_uint32_full_range(device, input_shapes, value_ranges, upper_limit):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.relu_max)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), upper_limit).to(torch.uint32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_max(input_tensor, upper_limit), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("upper_limit", [6, 100, 60000])
def test_relu_max_uint16_full_range(device, upper_limit):
    torch_input_tensor = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)

    golden_function = ttnn.get_golden_function(ttnn.relu_max)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), upper_limit).to(torch.uint16)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_max(input_tensor, upper_limit), dtype=torch.uint16)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("upper_limit", [6, 100, 200])
def test_relu_max_uint8_full_range(device, upper_limit):
    torch_input_tensor = create_banded_range_tensor((1, 1, 32, 32), [(0, 255)], dtype=torch.uint8)

    golden_function = ttnn.get_golden_function(ttnn.relu_max)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), upper_limit).to(torch.uint8)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_max(input_tensor, upper_limit), dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
@pytest.mark.parametrize("lower_limit", [0, 7, 1000, 2**24 + 1, 2**31, 2**32 - 1])
def test_relu_min_uint32_full_range(device, input_shapes, value_ranges, lower_limit):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.relu_min)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), lower_limit).to(torch.uint32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_min(input_tensor, lower_limit), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("lower_limit", [0, 7, 1000, 60000])
def test_relu_min_uint16_full_range(device, lower_limit):
    torch_input_tensor = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)

    golden_function = ttnn.get_golden_function(ttnn.relu_min)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), lower_limit).to(torch.uint16)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_min(input_tensor, lower_limit), dtype=torch.uint16)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("lower_limit", [0, 7, 50, 200])
def test_relu_min_uint8_full_range(device, lower_limit):
    torch_input_tensor = create_banded_range_tensor((1, 1, 32, 32), [(0, 255)], dtype=torch.uint8)

    golden_function = ttnn.get_golden_function(ttnn.relu_min)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), lower_limit).to(torch.uint8)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu_min(input_tensor, lower_limit), dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
def test_relu6_uint32_full_range(device, input_shapes, value_ranges):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    # torch.nn.functional.relu6 (the ttnn.relu6 golden) has no integer kernel
    # relu6 clamps to [0, 6], so the golden is min(x, 6) on an int64 view for unsigned inputs.
    torch_output_tensor = torch.min(torch_input_tensor.to(torch.int64), torch.tensor(6, dtype=torch.int64)).to(
        torch.uint32
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu6(input_tensor), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


def test_relu6_uint16_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)

    torch_output_tensor = torch.min(torch_input_tensor.to(torch.int64), torch.tensor(6, dtype=torch.int64)).to(
        torch.uint16
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu6(input_tensor), dtype=torch.uint16)

    assert torch.equal(output_tensor, torch_output_tensor)


def test_relu6_uint8_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 32, 32), [(0, 255)], dtype=torch.uint8)

    torch_output_tensor = torch.min(torch_input_tensor.to(torch.int64), torch.tensor(6, dtype=torch.int64)).to(
        torch.uint8
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.relu6(input_tensor), dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
def test_leaky_relu_uint32_full_range(device, input_shapes, value_ranges):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    # torch's leaky_relu golden has no integer kernel. But leaky_relu is just identity for unsigned inputs.
    torch_output_tensor = torch_input_tensor

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.leaky_relu(input_tensor, negative_slope=0.1), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


def test_leaky_relu_uint16_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 256, 256), [(0, 65535)], dtype=torch.uint16)

    torch_output_tensor = torch_input_tensor

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.leaky_relu(input_tensor, negative_slope=0.1), dtype=torch.uint16)

    assert torch.equal(output_tensor, torch_output_tensor)


def test_leaky_relu_uint8_full_range(device):
    torch_input_tensor = create_banded_range_tensor((1, 1, 32, 32), [(0, 255)], dtype=torch.uint8)

    torch_output_tensor = torch_input_tensor

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.leaky_relu(input_tensor, negative_slope=0.1), dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


# scalar 3 is an integer literal: with unary_remainder now a ScalarVariant, an int scalar on a
# bfloat16 input flows as the uint32 variant alternative (not float). It must still take the float
# reciprocal path (non-UINT32 input) and match the golden.
@pytest.mark.parametrize("scalar", [1.5, 2.0, 3])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_remainder(device, h, w, scalar):
    run_unary_test_with_float_remainder(device, h, w, scalar, ttnn.remainder)


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
@pytest.mark.parametrize("scalar", [1, 2, 7, 255, 65536, 2147483647, 2147483648, 4294967295])
def test_remainder_uint32_full_range(device, input_shapes, value_ranges, scalar):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), scalar, device=device).to(torch.uint32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(ttnn.remainder(input_tensor, scalar), dtype=torch.uint32)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("values", [[0, 1, 35, 41, 600, 2147483647, 2147483648, 4294967295]])
@pytest.mark.parametrize("scalar", [1, 3, 41, 256, 2147483647, 2147483648, 4294967295])
def test_remainder_uint32_scalar_edge_cases(device, values, scalar):
    torch_input_tensor = torch.tensor([values], dtype=torch.int64).to(torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    torch_output_tensor = golden_function(torch_input_tensor.to(torch.int64), scalar, device=device).to(torch.uint32)
    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, device=device, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.to_torch(ttnn.remainder(input_tensor, scalar), dtype=torch.uint32)
    assert torch.equal(output_tensor, torch_output_tensor), f"mismatch for divisor {scalar}"


@pytest.mark.parametrize("input_shapes", [torch.Size([1, 2, 32, 128])])
@pytest.mark.parametrize("value_ranges", [UINT32_BANDED_RANGES])
@pytest.mark.parametrize("scalar", [7, 255, 65536, 2147483648, 4294967295])
@pytest.mark.parametrize("relu_max_limit", [50, 1000])
def test_remainder_uint32_with_activations(device, input_shapes, value_ranges, scalar, relu_max_limit):
    torch_input_tensor = create_banded_range_tensor(input_shapes, value_ranges, dtype=torch.uint32)

    golden_function = ttnn.get_golden_function(ttnn.remainder)
    torch_remainder = golden_function(torch_input_tensor.to(torch.int64), scalar, device=device)
    torch_output_tensor = torch.clamp(torch_remainder, max=relu_max_limit).to(torch.uint32)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.to_torch(
        ttnn.remainder(
            input_tensor,
            scalar,
            activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU_MAX, relu_max_limit)],
        ),
        dtype=torch.uint32,
    )

    assert torch.equal(output_tensor, torch_output_tensor)


def test_remainder_divisor_guard(device, expect_error):
    uint32_tensor = ttnn.from_torch(
        torch.tensor([[5, 7, 10, 100]], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    # uint32 requires a positive integer divisor: zero and negative divisors are rejected.
    for bad_divisor in [0, -5]:
        with expect_error(RuntimeError, "Divisor must be positive"):
            ttnn.remainder(uint32_tensor, bad_divisor)

    # a float divisor on a uint32 tensor is rejected (it would silently truncate).
    with expect_error(RuntimeError, "integer scalar divisor"):
        ttnn.remainder(uint32_tensor, 3.0)


@pytest.mark.parametrize(
    "ttnn_op, ttnn_dtype, extra_kwargs",
    [
        (ttnn.sign, ttnn.int32, {}),
        (ttnn.sqrt, ttnn.int32, {}),
        (ttnn.neg, ttnn.uint32, {}),
        (ttnn.signbit, ttnn.uint32, {}),
        (ttnn.leaky_relu, ttnn.int32, {"negative_slope": 0.1}),
    ],
)
def test_unary_rejects_unsupported_integer_dtype(ttnn_op, ttnn_dtype, extra_kwargs, device, expect_error):
    torch_dtype = torch.int32 if ttnn_dtype == ttnn.int32 else torch.int64
    input_data = torch.zeros((1, 1, 32, 32), dtype=torch_dtype)
    input_tensor = ttnn.from_torch(input_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support integer input dtype"):
        ttnn_op(input_tensor, **extra_kwargs)


def test_unary_chain_checks_ops_before_typecast(device, expect_error):
    # FMOD has no integer kernel. Placed before the TYPECAST it would run on the raw int32 tile
    # bits, so the chain must be rejected; placed after the cast it sees bfloat16 and is accepted.
    input_tensor = ttnn.from_torch(
        torch.arange(-512, 512, dtype=torch.int32).reshape(1, 1, 32, 32),
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    fmod = ttnn.UnaryWithParam(ttnn.UnaryOpType.FMOD, 2.0)
    to_bfloat16 = ttnn.UnaryWithParam(
        ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.BFLOAT16.value
    )

    with expect_error(RuntimeError, "does not support integer input dtype"):
        ttnn.unary_chain(input_tensor, [fmod, to_bfloat16])

    # Only the position matters: the same ops with the cast first pass validation.
    ttnn.unary_chain(input_tensor, [to_bfloat16, fmod])


@pytest.mark.parametrize(
    "value, expected_params",
    [
        (2.5, [2.5]),
        (123456789, [123456789]),  # int32, exact
        (-(2**31), [-(2**31)]),
        (2**32 - 1, [2**32 - 1]),  # beyond int32: uint32, exact
        (2**32, [float(2**32)]),  # beyond uint32: float
        (True, [1.0]),
    ],
)
def test_unary_with_param_stores_python_scalars(value, expected_params):
    # The tuple form and a copy must store the value as the constructor does: ints within int32 / uint32 exactly.
    op = ttnn.UnaryOpType.MUL_UNARY_SFPU
    for built in (
        ttnn.UnaryWithParam(op, value),
        ttnn.UnaryWithParam((op, value)),
        ttnn.UnaryWithParam(ttnn.UnaryWithParam(op, value)),
    ):
        assert built.params == expected_params, f"{value!r} stored as {built.params}"
        assert [type(p) for p in built.params] == [type(p) for p in expected_params], f"{value!r}: {built.params}"
        assert built.op_type == op
        assert repr(built).startswith("UnaryWithParam(op_type=UnaryOpType::MUL_UNARY_SFPU, params=[")
    # Float-only ops (matmul, conv) take the activation with its parameters converted to float.
    config = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(op, value))
    assert config.activation.params == torch.tensor(expected_params, dtype=torch.float64).float().tolist()
    config.activation = ttnn.UnaryWithParam(op, value, value)
    assert config.activation.params == 2 * torch.tensor(expected_params, dtype=torch.float64).float().tolist()
    # The sweeps replay traced activations by type name, read-back ones included.
    from tests.sweep_framework.sweep_utils.op_kwargs_utils import _parse_unary_with_param

    traced = {"type": type(config.activation).__name__, "value": repr(config.activation)}
    assert _parse_unary_with_param(traced).op_type == op, f"traced read-back activation not replayed: {traced}"


@pytest.mark.parametrize(
    "typecast_param",
    [
        # Given Python ints, UnaryWithParam holds int32 parameters; given floats, float ones.
        # The cast's target dtype must be read from whichever type backs the TYPECAST.
        pytest.param(lambda op, *ps: ttnn.UnaryWithParam(op, *map(float, ps)), id="float_params"),
        pytest.param(ttnn.UnaryWithParam, id="int_params"),
    ],
)
@pytest.mark.parametrize(
    "op_type, scalar, torch_op",
    [
        (ttnn.UnaryOpType.UNARY_GT, 2.0, torch.gt),
        (ttnn.UnaryOpType.UNARY_GT, 0.5, torch.gt),
        (ttnn.UnaryOpType.UNARY_GT, -3.0, torch.gt),
        (ttnn.UnaryOpType.UNARY_EQ, 2.0, torch.eq),
    ],
)
def test_unary_chain_ops_after_typecast_use_cast_dtype(device, typecast_param, op_type, scalar, torch_op):
    # After TYPECAST(INT32->FLOAT32) the tile holds float32, so a relational op placed after the cast
    # must be generated for FLOAT32 (the float compare against the scalar) and not for the tensor's
    # INT32 (the int32 compare, which reads the float bits as integers). The trailing cast back to
    # INT32 gives the chain a well-defined output dtype so the result can be checked exactly.
    torch_input = torch.arange(-512, 512, dtype=torch.int32).reshape(1, 1, 32, 32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    to_float32 = typecast_param(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.FLOAT32.value)
    to_int32 = typecast_param(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.INT32.value)

    output = ttnn.unary_chain(input_tensor, [to_float32, ttnn.UnaryWithParam(op_type, scalar), to_int32])

    expected = torch_op(torch_input.to(torch.float32), scalar).to(torch.int32)
    assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize(
    "ttnn_op, extra_kwargs",
    [
        (ttnn.abs, {}),
        (ttnn.neg, {}),
        (ttnn.sign, {}),
        (ttnn.relu, {}),
        (ttnn.square, {}),
        (ttnn.sqrt, {}),
        (ttnn.sigmoid, {}),
        (ttnn.exp, {}),
        (ttnn.floor, {}),
        (ttnn.eqz, {}),
        (ttnn.bitwise_not, {}),
        (ttnn.leaky_relu, {"negative_slope": 0.1}),
        (ttnn.fill, {"fill_value": 7}),
    ],
)
def test_unary_rejects_int8_input(ttnn_op, extra_kwargs, device, expect_error):
    input_data = torch.zeros((1, 1, 32, 32), dtype=torch.int8)
    input_tensor = ttnn.from_torch(input_data, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support integer input dtype"):
        ttnn_op(input_tensor, **extra_kwargs)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "op",
    [
        lambda x: ttnn.bitwise_not(x),
        lambda x: ttnn.bitwise_and(x, 3),
        lambda x: ttnn.bitwise_or(x, 3),
        lambda x: ttnn.bitwise_xor(x, 3),
        lambda x: ttnn.bitwise_left_shift(x, 1),
        lambda x: ttnn.bitwise_right_shift(x, 1),
    ],
    ids=["bitwise_not", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift"],
)
def test_unary_integer_only_ops_reject_float_input(dtype, op, device, expect_error):
    input_data = torch.randn((32, 32))
    input_tensor = ttnn.from_torch(input_data, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "requires an integer input dtype"):
        op(input_tensor)


@pytest.mark.parametrize(
    "ttnn_fn, golden_fn",
    [
        (ttnn.identity, lambda x: x),
        (lambda t: ttnn.typecast(t, ttnn.int32), lambda x: x.to(torch.int32)),
        (lambda t: ttnn.typecast(t, ttnn.float32), lambda x: x.to(torch.float32)),
        (lambda t: ttnn.typecast(t, ttnn.bfloat16), lambda x: x.to(torch.bfloat16)),
        (lambda t: ttnn.bitcast(t, ttnn.uint8), lambda x: x.view(torch.uint8)),
    ],
    ids=["identity", "typecast_int32", "typecast_float32", "typecast_bfloat16", "bitcast_uint8"],
)
def test_unary_int8_copy_ops(ttnn_fn, golden_fn, device):
    torch_input = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).repeat(4).reshape(1, 1, 32, 32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    expected = golden_fn(torch_input)
    output = ttnn.to_torch(ttnn_fn(input_tensor))
    assert torch.equal(output.to(expected.dtype), expected)


@pytest.mark.parametrize("scalar", [1.5, 2.0])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_fmod(device, h, w, scalar):
    run_unary_test_with_float(device, h, w, scalar, ttnn.fmod)


@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_asin_fixed(device, h, w):
    run_unary_test_fixed(device, h, w, 90, ttnn.asin, ulp=2, allow_nonfinite=True)


@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
def test_acos_fixed(device, h, w):
    run_unary_test_fixed(device, h, w, 90, ttnn.acos, ulp=2, allow_nonfinite=True)


def run_unary_test_bitwise_not(device, h, w, fill_value, ttnn_function):
    torch.manual_seed(0)

    torch_input_tensor = torch.full(size=(h, w), fill_value=fill_value).to(torch.int32)
    golden_function = ttnn.get_golden_function(ttnn_function)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn_function(input_tensor)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
@pytest.mark.parametrize("fill_value", [-2147483647, 2147483648, 7534, 225, 97, 3])
def test_bitwise_not(device, h, w, fill_value):
    run_unary_test_bitwise_not(device, h, w, fill_value, ttnn.bitwise_not)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_unary_floor(input_shapes, device):
    in_data1 = torch.empty(input_shapes, dtype=torch.float32).uniform_(-43566, 43565)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.floor(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.floor)
    golden_tensor = golden_function(in_data1)
    output_tensor = ttnn.to_torch(output_tensor)
    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_unary_ceil(input_shapes, device):
    in_data1 = torch.empty(input_shapes, dtype=torch.float32).uniform_(-43566, 43565)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.ceil(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.ceil)
    golden_tensor = golden_function(in_data1)
    output_tensor = ttnn.to_torch(output_tensor)
    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [128])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_alt_complex_rotate90(device, h: int, w: int, dtype: ttnn.DataType):
    ttnn_function = ttnn.alt_complex_rotate90
    golden_function = ttnn.get_golden_function(ttnn_function)

    torch.manual_seed(0)

    tt_input = ttnn.from_torch(torch.randn([h, w]), device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype)
    torch_input = ttnn.to_torch(tt_input)

    torch_output = golden_function(torch_input, device=device)
    tt_output = ttnn_function(tt_input)

    assert torch.equal(torch_output, ttnn.to_torch(tt_output))


@pytest.mark.parametrize(
    "low, high, torch_dtype, ttnn_dtype, input_shapes",
    [
        (0, 2, torch.int32, ttnn.uint16, torch.Size([32, 32])),  # Small range
        (0, 65535, torch.int32, ttnn.uint16, torch.Size([1, 3, 320, 384])),  # Full uint16 range
        (0, 2, torch.uint32, ttnn.uint32, torch.Size([32, 32])),  # Small range
        (0, 4294967295, torch.uint32, ttnn.uint32, torch.Size([1, 3, 320, 384])),  # Full uint32 range
    ],
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.eqz,
        ttnn.nez,
    ],
)
def test_unary_zero_comp_uint_ttnn(input_shapes, low, high, torch_dtype, ttnn_dtype, ttnn_function, device):
    in_data = torch.randint(low, high, input_shapes, dtype=torch_dtype)
    zeroize_prob = 0.50
    if zeroize_prob > 0:
        zero_mask = torch.rand(in_data.shape) < zeroize_prob
        in_data = in_data.to(torch.int64) if ttnn_dtype == ttnn.uint32 else in_data
        in_data = in_data.masked_fill(zero_mask, 0)
        in_data = in_data.to(torch.uint32) if ttnn_dtype == ttnn.uint32 else in_data
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    cq_id = 0
    output_tensor = ttnn_function(input_tensor, queue_id=cq_id)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data)

    output_tensor = ttnn.to_torch(output_tensor).to(golden_tensor.dtype)
    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([64, 64])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.eqz,
        ttnn.nez,
        ttnn.ltz,
        ttnn.lez,
        ttnn.gtz,
        ttnn.gez,
    ],
)
def test_unary_zero_comp_edge_case(input_shapes, ttnn_function, device):
    # Generate a uniform range of values across the valid int32 range
    num_elements = torch.prod(torch.tensor(input_shapes)).item()
    uniform_values = torch.linspace(-2147483647, 2147483647, num_elements, dtype=torch.int32)

    corner_cases = torch.tensor([0, 1, -1, 2147483647, -2147483647], dtype=torch.int32)
    in_data = torch.cat([uniform_values, corner_cases])

    in_data = in_data[-num_elements:].reshape(input_shapes)
    # Ensure zeros appear in every tile/page: zero out every k-th element
    k = 64
    flat = in_data.view(-1)
    flat[::k] = 0
    in_data = flat.view(input_shapes)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_function(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data)

    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([64, 64])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize("scalar", [-54, -1, 0, 1, 13])
@pytest.mark.parametrize("ttnn_op", [ttnn.ne, ttnn.eq, ttnn.gt, ttnn.lt, ttnn.ge, ttnn.le])
def test_unary_comp_ops(input_shapes, scalar, ttnn_op, device):
    # Generate a uniform range of values across the valid int32 range
    num_elements = int(torch.prod(torch.tensor(input_shapes)).item())
    uniform_values = torch.linspace(-2147483647, 2147483647, num_elements, dtype=torch.int32)

    corner_cases = torch.tensor([0, -0, 1, -1, 2147483647, -2147483647, -100, -54, 13, 29], dtype=torch.int32)
    in_data = torch.cat([uniform_values, corner_cases])

    in_data = in_data[-num_elements:].reshape(input_shapes)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, scalar)
    golden_function = ttnn.get_golden_function(ttnn_op)
    golden_tensor = golden_function(in_data, scalar)

    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.016),
        (torch.bfloat16, ttnn.bfloat16, 0.012),
        (torch.bfloat16, ttnn.bfloat8_b, 0.24),
    ],
)
def test_unary_tanhshrink_ttnn(input_shapes, torch_dtype, ttnn_dtype, atol, device):
    torch.manual_seed(0)
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.tanhshrink(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.tanhshrink)
    golden_tensor = golden_function(in_data1)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize(
    "input_shapes",
    ((torch.Size([2, 1024, 1024])),),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.silu,
        ttnn.tanhshrink,
        ttnn.hardsigmoid,
    ],
)
def test_unary_edge_case_ttnn(input_shapes, ttnn_function, device):
    in_data = create_full_range_tensor(input_shapes, torch.bfloat16)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn_function(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data)

    assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.011),
        (torch.bfloat16, ttnn.bfloat16, 0.032),
        (torch.bfloat16, ttnn.bfloat8_b, 0.3),
    ],
)
@pytest.mark.parametrize("ttnn_function", [ttnn.silu, ttnn.swish])
def test_unary_silu_swish_ttnn(input_shapes, torch_dtype, ttnn_dtype, ttnn_function, device, atol):
    torch.manual_seed(0)
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn_function(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize("ttnn_function", [ttnn.silu, ttnn.swish])
def test_unary_silu_swish_threshold(ttnn_function, device):
    in_data1 = torch.tensor([[-1.0, 0.0, 0.5, 1.0, 1.5, 3.5, 5.0, 5.2, 5.5]], dtype=torch.bfloat16)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_function(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=0.032)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, low, high",
    [
        (torch.bfloat16, ttnn.bfloat16, -100, 1),
        (torch.float32, ttnn.float32, -100, 1),
        (torch.bfloat16, ttnn.bfloat8_b, -100, 1),
        (torch.bfloat16, ttnn.bfloat8_b, 1, 100),
    ],
)
@pytest.mark.parametrize("ttnn_function", [ttnn.acosh, ttnn.asinh])
def test_unary_inverse_hyperbolic_edge_case_ttnn(
    input_shapes, device, torch_dtype, ttnn_dtype, low, high, ttnn_function
):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(low, high)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)
    output_tensor = ttnn_function(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data1, device=device)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(
            expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=2, allow_nonfinite=True
        )
    else:
        # PCC masks non-finite entries, so check the non-finite layout before PCC on the finite slice.
        output_torch = ttnn.to_torch(output_tensor)
        g_isnan, d_isnan = torch.isnan(golden_tensor), torch.isnan(output_torch)
        g_isinf, d_isinf = torch.isinf(golden_tensor), torch.isinf(output_torch)
        if ttnn_dtype == ttnn.float32:
            # float32 preserves IEEE semantics; require exact NaN/Inf mask + Inf-sign equivalence.
            torch.testing.assert_close(g_isnan, d_isnan, msg="NaN positions differ between golden and device")
            torch.testing.assert_close(g_isinf, d_isinf, msg="Inf positions differ between golden and device")
            inf_both = g_isinf & d_isinf
            if inf_both.any():
                torch.testing.assert_close(
                    torch.signbit(golden_tensor[inf_both]),
                    torch.signbit(output_torch[inf_both]),
                    msg="Inf signs differ between golden and device",
                )
        else:
            # bfloat8_b acosh of out-of-domain inputs returns ±Inf on device where the golden returns
            # NaN — a pre-existing semantic gap. Still require that the non-finite *positions* match
            # so a regression that returns finite values for out-of-domain inputs is caught.
            g_nonfinite = ~torch.isfinite(golden_tensor)
            d_nonfinite = ~torch.isfinite(output_torch)
            torch.testing.assert_close(
                g_nonfinite, d_nonfinite, msg="Non-finite positions differ between golden and device"
            )
        finite_mask = torch.isfinite(golden_tensor) & torch.isfinite(output_torch)
        assert_with_pcc(output_torch[finite_mask], golden_tensor[finite_mask], pcc=0.999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_unary_asinh_ttnn(input_shapes, torch_dtype, ttnn_dtype, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.asinh(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.asinh)
    golden_tensor = golden_function(in_data1, device=device)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=2)
    else:
        assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor, pcc=0.9999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
@pytest.mark.parametrize(
    "low, high",
    [(-0.9, 1), (-100, 100)],
)
def test_unary_atanh_ttnn(input_shapes, torch_dtype, ttnn_dtype, low, high, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(low, high)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)
    output_tensor = ttnn.atanh(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.atanh)
    golden_tensor = golden_function(in_data1)

    assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor, pcc=0.999)


def _run_inverse_hyperbolic_special_cases(device, ttnn_function, torch_function, values):
    """Assert the device kernel matches the torch golden bit-pattern-wise on hand-picked
    special-case inputs (boundary singularities, NaN/inf propagation, sign handling)."""
    in_data = torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn_function(input_tensor))
    golden_tensor = torch_function(in_data)

    for idx in range(in_data.numel()):
        x = in_data.flatten()[idx].item()
        got = output_tensor.flatten()[idx].item()
        want = golden_tensor.flatten()[idx].item()
        if torch.isnan(torch.tensor(want)):
            assert torch.isnan(torch.tensor(got)), f"{ttnn_function.__name__}({x}): expected NaN, got {got}"
        elif torch.isinf(torch.tensor(want)):
            assert got == want, f"{ttnn_function.__name__}({x}): expected {want}, got {got}"
        else:
            assert torch.isclose(
                torch.tensor(got), torch.tensor(want), atol=1e-5, rtol=1e-4
            ), f"{ttnn_function.__name__}({x}): expected {want}, got {got}"


def test_unary_atanh_special_cases_ttnn(device):
    # x = 0 -> +0, x = +/-1 -> +/-inf, |x| > 1 -> NaN, NaN -> NaN, plus sign handling.
    _run_inverse_hyperbolic_special_cases(
        device,
        ttnn.atanh,
        torch.atanh,
        [0.0, 1.0, -1.0, 1.5, -2.0, float("nan"), 0.5, -0.5, 1e-4, -1e-4],
    )


def test_unary_asinh_special_cases_ttnn(device):
    # x = 0 -> +0, x = +/-inf -> +/-inf, NaN -> NaN, small-x and large-x regions, sign handling.
    _run_inverse_hyperbolic_special_cases(
        device,
        ttnn.asinh,
        torch.asinh,
        [0.0, float("inf"), float("-inf"), float("nan"), 1e-4, -1e-4, 100.0, -100.0, 0.5, -0.5],
    )


def test_unary_acosh_special_cases_ttnn(device):
    # x < 1 -> NaN, x = 1 -> +0, x = +inf -> +inf, NaN -> NaN, near-1 and large-x regions.
    _run_inverse_hyperbolic_special_cases(
        device,
        ttnn.acosh,
        torch.acosh,
        [0.5, 1.0, float("inf"), float("nan"), 1.0001, 1.5, 100.0, 1e6],
    )


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
    ],
)
# Each lambd is baked into the kernel, so every value is a separate compile. Small lambd values are
# swept over every bfloat16 / a float32 grid in test_unary_category4_*.py; these cover a small and a
# large lambd relative to the [-100, 100] input range.
@pytest.mark.parametrize(
    "param",
    (0.65, 58.6),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.hardshrink,
        ttnn.softshrink,
    ],
)
def test_unary_shrink_functions_ttnn(input_shapes, param, torch_dtype, ttnn_dtype, ttnn_function, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_function(input_tensor, lambd=param)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data, lambd=param)

    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "param",
    (7.0, 58.5),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.hardshrink,
        ttnn.softshrink,
    ],
)
def test_unary_shrink_functions_bf8b_ttnn(input_shapes, param, ttnn_function, device):
    in_data = torch.empty(input_shapes, dtype=torch.bfloat16).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    in_data = ttnn.to_torch(input_tensor, dtype=torch.bfloat16)

    output_tensor = ttnn_function(input_tensor, lambd=param)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data, lambd=param)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=0.02)


@pytest.mark.parametrize(
    "input_shapes",
    ((torch.Size([2, 1024, 1024])),),
)
@pytest.mark.parametrize(
    "param",
    (0.45, 7.7, 197.2, 1e5),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.hardshrink,
        ttnn.softshrink,
    ],
)
def test_unary_shrink_functions_edge_case_ttnn(input_shapes, param, ttnn_function, device):
    in_data = create_full_range_tensor(input_shapes, torch.bfloat16)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn_function(input_tensor, lambd=param)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data, lambd=param)

    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.0015),
        (torch.bfloat16, ttnn.bfloat16, 0.004),
        (torch.bfloat16, ttnn.bfloat8_b, 0.004),
    ],
)
def test_unary_softsign_ttnn(input_shapes, torch_dtype, ttnn_dtype, atol, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.softsign(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.softsign)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.0004),
        (torch.bfloat16, ttnn.bfloat16, 0.004),
        (torch.bfloat16, ttnn.bfloat8_b, 0.015),
    ],
)
def test_unary_hardsigmoid_ttnn(input_shapes, torch_dtype, ttnn_dtype, atol, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.hardsigmoid(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.hardsigmoid)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize("low, high", [(-3, 3), (-100, 100)])  # computation range
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.0012),
        (torch.bfloat16, ttnn.bfloat16, 0.016),
    ],
)
def test_unary_hardswish_ttnn(input_shapes, low, high, torch_dtype, ttnn_dtype, atol, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(low, high)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.hardswish(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.hardswish)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize("torch_dtype,ttnn_dtype", [(torch.int32, ttnn.int32), (torch.uint32, ttnn.uint32)])
def test_unary_hardswish_rejects_integer_input(torch_dtype, ttnn_dtype, device, expect_error):
    input_data = torch.zeros((1, 1, 32, 32), dtype=torch_dtype)
    input_tensor = ttnn.from_torch(input_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support integer input dtype"):
        ttnn.hardswish(input_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize("low, high", [(-100, -3), (-2, 2), (3, 100)])
def test_unary_hardswish_bf8b_ttnn(input_shapes, low, high, device):
    in_data1 = torch.empty(input_shapes, dtype=torch.bfloat16).uniform_(low, high)

    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    in_data1 = ttnn.to_torch(input_tensor1, dtype=torch.bfloat16)

    output_tensor = ttnn.hardswish(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.hardswish)
    golden_tensor = golden_function(in_data1, device=device)

    assert_allclose(output_tensor, golden_tensor, atol=0.025)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
# float32 and bfloat16 bounds are swept exhaustively in test_unary_category6_*.py::test_hardtanh*.
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (-26.5, 33.6),
    ],
)
def test_unary_hardtanh_ttnn(input_shapes, torch_dtype, ttnn_dtype, min_val, max_val, device):
    torch.manual_seed(0)
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.hardtanh(input_tensor1, min_val=min_val, max_val=max_val)
    golden_function = ttnn.get_golden_function(ttnn.hardtanh)
    golden_tensor = golden_function(in_data1, min_val=min_val, max_val=max_val)

    assert_equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_unary_signbit_ttnn(input_shapes, torch_dtype, ttnn_dtype, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data = ttnn.to_torch(input_tensor, dtype=torch_dtype)

    output_tensor = ttnn.signbit(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.signbit)
    golden_tensor = golden_function(in_data)

    assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


def test_unary_signbit_int32_edge_case_ttnn(device):
    in_data = torch.tensor([-2147483648, 2147483647, +0, -0, 0], dtype=torch.int32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.signbit(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.signbit)
    golden_tensor = golden_function(in_data)

    assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (None, None),
        (-29.4, None),
        (None, 18.0),
        (-10.5, 34.5),
        (12.5, 82.5),
        (1, -1),
        (0, 0),
        (0, 1),
    ],
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
    ],
)
def test_unary_clamp_tss_float_ttnn(input_shapes, min_val, max_val, torch_dtype, ttnn_dtype, device, expect_error):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-10, 10)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    min = min_val
    max = max_val
    if min is None and max is None:
        with expect_error(RuntimeError, "Only one of 'min' or 'max' can be None. Please provide one value"):
            ttnn.clamp(input_tensor1, min, max)
    else:
        output_tensor = ttnn.clamp(input_tensor1, min, max)
        golden_function = ttnn.get_golden_function(ttnn.clamp)
        golden_tensor = golden_function(in_data1, min, max)
        assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.float32, ttnn.float32, 0.001),
        (torch.bfloat16, ttnn.bfloat16, 0.008),
    ],
)
def test_unary_tanh_ttnn(input_shapes, torch_dtype, ttnn_dtype, atol, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-10, 10)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.tanh(input_tensor1)
    golden_function = ttnn.get_golden_function(ttnn.tanh)
    golden_tensor = golden_function(in_data1)

    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_unary_tanh_approx_ttnn(input_shapes, torch_dtype, ttnn_dtype, device):
    in_data1 = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-10, 10)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data1 = ttnn.to_torch(input_tensor1, dtype=torch_dtype)

    output_tensor = ttnn.tanh(input_tensor1, fast_and_approximate_mode=True)
    golden_function = ttnn.get_golden_function(ttnn.tanh)
    golden_tensor = golden_function(in_data1)

    # atol tracks the approximate LUT's 0.0184 max abs error plus bfloat8_b quantization room.
    assert_allclose(output_tensor, golden_tensor, rtol=1e-05, atol=0.03)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_unary_square_uint16_ttnn(input_shapes, device):
    in_data = torch.randint(
        0, 255, input_shapes, dtype=torch.int32
    )  # Beyond 255 leads to overflow of uint16 range, since it a square op.
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)

    cq_id = 0
    output_tensor = ttnn.square(input_tensor, queue_id=cq_id)
    golden_function = ttnn.get_golden_function(ttnn.square)
    golden_tensor = golden_function(in_data)
    output_tensor = ttnn.typecast(output_tensor, dtype=ttnn.uint32)
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch.int32)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (None, None),
        (-29, None),
        (None, 18),
        (-10, 34),
        (12, 82),
        (1, -1),
        (0, 0),
        (0, 1),
    ],
)
def test_unary_clamp_tss_int32_ttnn(input_shapes, min_val, max_val, device, expect_error):
    torch.manual_seed(0)
    in_data1 = torch.randint(-100, 100, input_shapes, dtype=torch.int32)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    min = min_val
    max = max_val
    if min is None and max is None:
        with expect_error(RuntimeError, "Only one of 'min' or 'max' can be None. Please provide one value"):
            ttnn.clamp(input_tensor1, min, max)
    else:
        output_tensor = ttnn.clamp(input_tensor1, min, max)
        golden_function = ttnn.get_golden_function(ttnn.clamp)
        golden_tensor = golden_function(in_data1, min, max)
        assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_unary_cosh_ttnn(input_shapes, torch_dtype, ttnn_dtype, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-9, 9)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data = ttnn.to_torch(input_tensor, dtype=torch_dtype)

    output_tensor = ttnn.cosh(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.cosh)
    golden_tensor = golden_function(in_data)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)
    elif ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor, pcc=0.999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_unary_sinh_ttnn(input_shapes, torch_dtype, ttnn_dtype, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-9, 9)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data = ttnn.to_torch(input_tensor, dtype=torch_dtype)

    output_tensor = ttnn.sinh(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.sinh)
    golden_tensor = golden_function(in_data)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)
    elif ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor, pcc=0.999)


# NOTE: test_unary_rpow_ttnn (random bfloat16 sample, exponents 0.5-10.0) removed;
# fully superseded by the exhaustive (all bf16 bit patterns, same exponents plus more,
# same PCC/allclose thresholds) test_rpow_op in test_unary_category4_bfloat16.py.


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype, atol",
    [
        (torch.bfloat16, ttnn.bfloat8_b, 0.05),
    ],
)
def test_unary_cbrt_ttnn(input_shapes, torch_dtype, ttnn_dtype, atol, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data = ttnn.to_torch(input_tensor, dtype=torch_dtype)

    output_tensor = ttnn.cbrt(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.cbrt)
    golden_tensor = golden_function(in_data)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1.0)
    else:
        assert_allclose(ttnn.to_torch(output_tensor), golden_tensor, rtol=1e-05, atol=atol)


@pytest.mark.parametrize("ttnn_op", [ttnn.isinf, ttnn.isnan, ttnn.isposinf, ttnn.isneginf, ttnn.isfinite])
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_inf_nan_check(ttnn_op, torch_dtype, ttnn_dtype, device):
    in_data = torch.tensor(
        [float("-inf"), float("inf"), float("nan"), 5.0, -5.0, 0.0, -0.0, 1e38, 1e-45, 3.4e38, -3.4e38],
        dtype=torch_dtype,
    )
    input_tensor = ttnn.from_torch(
        in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True
    )

    output_tensor = ttnn_op(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn_op)
    golden_tensor = golden_function(in_data)

    assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
# Slopes 0.01, 0.1 and 1.0 are covered for float32 and bfloat16 by test_unary_category4_*.py.
@pytest.mark.parametrize("negative_slope", [5.75, 10.0])
def test_unary_leaky_relu_ttnn(input_shapes, negative_slope, torch_dtype, ttnn_dtype, device):
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_dtype == ttnn.bfloat8_b:
        in_data = ttnn.to_torch(input_tensor, dtype=torch_dtype)

    output_tensor = ttnn.leaky_relu(input_tensor, negative_slope=negative_slope)
    golden_function = ttnn.get_golden_function(ttnn.leaky_relu)
    golden_tensor = golden_function(in_data, negative_slope=negative_slope)

    if ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(ttnn.to_torch(output_tensor), golden_tensor, pcc=0.999)
    else:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 1, 3, 64, 12])),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
@pytest.mark.parametrize("ttnn_op", [ttnn.rsqrt, ttnn.sqrt])
@pytest.mark.parametrize("fast_approx_mode", [True, False])
def test_unary_root_ops_ttnn(input_shapes, torch_dtype, ttnn_dtype, ttnn_op, fast_approx_mode, device):
    torch.manual_seed(0)
    if fast_approx_mode:
        in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(1, 100)
    else:
        in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, fast_and_approximate_mode=fast_approx_mode)
    golden_function = ttnn.get_golden_function(ttnn_op)
    golden_tensor = golden_function(in_data)

    if fast_approx_mode:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=2)
    else:
        output_tensor = ttnn.to_torch(output_tensor, dtype=torch_dtype)
        if torch_dtype == torch.bfloat16:
            # Check if both tensors have non-finite values at the same indices
            golden_nonfinite = ~torch.isfinite(golden_tensor)
            output_nonfinite = ~torch.isfinite(output_tensor)

            # Verify non-finite values occur at the same indices
            assert torch.equal(
                golden_nonfinite, output_nonfinite
            ), f"Non-finite values don't match at the same indices."

            # For finite values, check all of them
            finite_mask = torch.isfinite(golden_tensor) & torch.isfinite(output_tensor)
            if finite_mask.any():
                assert_with_ulp(
                    expected_result=golden_tensor[finite_mask],
                    actual_result=output_tensor[finite_mask],
                    ulp_threshold=2,
                    allow_nonfinite=False,
                )
        else:
            assert_with_ulp(
                expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=2, allow_nonfinite=True
            )


@pytest.mark.parametrize(
    "param",
    (-1.5, 0.0, 1.7),
)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
def test_unary_rdiv_inf_nan_check(param, rounding_mode, device):
    dtype = torch.bfloat16
    if dtype == torch.bfloat16 and param == 0.0:
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    in_data = torch.zeros(torch.Size([1, 1, 32, 32]), dtype=dtype)
    input_tensor = ttnn.from_torch(
        in_data,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.rdiv(input_tensor, param, rounding_mode=rounding_mode)
    golden_function = ttnn.get_golden_function(ttnn.rdiv)
    golden_tensor = golden_function(in_data, param, rounding_mode=rounding_mode)

    assert torch.equal(golden_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([3, 128, 32])),
        (torch.Size([1, 1, 3, 64, 12])),
    ),
)
# The divisor is baked into the kernel, so every value is a separate compile. Divisors 1.0, -1.0,
# 2.5 and 100.0 in every rounding mode are covered in test_unary_category6_*.py::test_rdiv*.
@pytest.mark.parametrize(
    "param",
    (-43.7, 0.45),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
def test_unary_rdiv_ttnn(input_shapes, torch_dtype, ttnn_dtype, param, rounding_mode, device):
    torch.manual_seed(0)
    in_data = torch.empty(input_shapes, dtype=torch_dtype).uniform_(-100, 100)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.rdiv(input_tensor, param, rounding_mode=rounding_mode)
    golden_function = ttnn.get_golden_function(ttnn.rdiv)
    golden_tensor = golden_function(in_data, param, rounding_mode=rounding_mode)
    output_tensor = ttnn.to_torch(output_tensor)

    if (rounding_mode != None) and (torch_dtype == torch.bfloat16):
        assert_with_pcc(golden_tensor, output_tensor, pcc=0.999)
    else:
        assert_with_ulp(
            expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=3, allow_nonfinite=True
        )


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "input_vals, torch_input_dtype, torch_output_dtype, ttnn_input_dtype, ttnn_output_dtype",
    [
        # uint16 -> bfloat16 conversions
        ([16457, 16429, 32641], torch.uint16, torch.bfloat16, ttnn.uint16, ttnn.bfloat16),
        ([0, 0, 0], torch.uint16, torch.bfloat16, ttnn.uint16, ttnn.bfloat16),
        ([65535, 65534, 65533], torch.uint16, torch.bfloat16, ttnn.uint16, ttnn.bfloat16),
        ([31744, 64512], torch.uint16, torch.bfloat16, ttnn.uint16, ttnn.bfloat16),
        # bfloat16 -> uint16 conversions
        ([3.140625, 2.703125, 0.0], torch.bfloat16, torch.uint16, ttnn.bfloat16, ttnn.uint16),
        ([1.0, -1.0, 0.0], torch.bfloat16, torch.uint16, ttnn.bfloat16, ttnn.uint16),
        # int32 -> uint32 conversions
        ([-1, 0, 2147483647], torch.int32, torch.uint32, ttnn.int32, ttnn.uint32),
        # uint32 -> float32 conversions
        ([16457, 16429, 32641], torch.uint32, torch.float32, ttnn.uint32, ttnn.float32),
        ([1078523331, 1078523332], torch.uint32, torch.float32, ttnn.uint32, ttnn.float32),
    ],
)
def test_unary_bitcast_ttnn(
    input_shapes, input_vals, torch_input_dtype, torch_output_dtype, ttnn_input_dtype, ttnn_output_dtype, device
):
    """Test bitcast operation - reinterprets bit pattern without conversion"""
    # Create PyTorch reference
    x_torch = torch.tensor(input_vals, dtype=torch_input_dtype)
    y_torch = x_torch.view(torch_output_dtype)

    # Pad input to match tile size
    num_elements = torch.prod(torch.tensor(input_shapes)).item()
    padded_vals = input_vals + [0] * (num_elements - len(input_vals))

    # Create PyTorch tensor and convert to TTNN tensor
    padded_torch_tensor = torch.tensor(padded_vals, dtype=torch_input_dtype).reshape(input_shapes)
    input_tensor = ttnn.from_torch(
        padded_torch_tensor,
        dtype=ttnn_input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    # Perform bitcast
    output_tensor = ttnn.bitcast(input_tensor, ttnn_output_dtype)
    # Convert to ROW_MAJOR layout before converting to torch (bitcast preserves input layout)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    # Convert to torch tensor
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch_output_dtype)

    if padded_torch_tensor.element_size() == 4:
        assert torch.equal(output_tensor.view(torch.int32), padded_torch_tensor.view(torch.int32))
        return

    # Extract the relevant values from the output tensor (first len(input_vals) elements)
    output_vals = output_tensor.flatten()[: len(input_vals)].tolist()
    expected_vals = y_torch.tolist()

    # Compare values
    # Note: NaN values may convert to inf due to hardware packer limitation
    # For non-NaN, non-inf values, we expect exact match
    for i, (expected, actual) in enumerate(zip(expected_vals, output_vals)):
        if torch.isnan(torch.tensor(expected)):
            # NaN values may convert to inf in bfloat16 due to packer hardware limitation
            assert torch.isinf(torch.tensor(actual)) or torch.isnan(
                torch.tensor(actual)
            ), f"Value {i}: Expected NaN, got {actual}"
        elif torch.isinf(torch.tensor(expected)):
            # Inf values should match
            assert torch.isinf(torch.tensor(actual)), f"Value {i}: Expected Inf, got {actual}"
        else:
            assert expected == actual, f"Value {i}: Expected {expected}, got {actual}"


@pytest.mark.parametrize(
    "input_shape",
    (
        torch.Size([3, 128, 32]),
        torch.Size([1, 1, 3, 64, 12]),
    ),
)
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
@pytest.mark.parametrize(
    "low, high",
    [
        (-100, 100),
        (-1, 2),
        (0, 2),
    ],
)
# eps clamping is swept in test_unary_category6_*.py::test_logit*.
@pytest.mark.parametrize("scalar", [0.25])
def test_unary_logit(input_shape, scalar, torch_dtype, ttnn_dtype, high, low, device):
    torch.manual_seed(0)
    in_data = torch.empty(input_shape, dtype=torch_dtype).uniform_(low, high)
    input_tensor_a = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.logit(input_tensor_a, eps=scalar)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.logit)
    golden_tensor = golden_function(in_data, eps=scalar)

    if ttnn_dtype == ttnn.bfloat16:
        assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)
    else:
        assert_allclose(output_tensor, golden_tensor, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("input_shape", (torch.Size([3, 128, 32]),))
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
@pytest.mark.parametrize("eps", [0.0, 1.0, None])
def test_unary_logit_edge_cases(input_shape, torch_dtype, ttnn_dtype, device, eps):
    torch.manual_seed(0)
    in_data = torch.empty(input_shape, dtype=torch_dtype).uniform_(-1, 1.1)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.logit(input_tensor, eps=eps)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.logit)
    golden_tensor = golden_function(in_data, eps=eps)

    if ttnn_dtype == ttnn.bfloat16:
        assert torch.equal(
            ~torch.isfinite(golden_tensor), ~torch.isfinite(output_tensor)
        ), "Non-finite values don't match at the same indices."
        finite_mask = torch.isfinite(golden_tensor) & torch.isfinite(output_tensor)
        if finite_mask.any():
            assert_with_ulp(
                expected_result=golden_tensor[finite_mask], actual_result=output_tensor[finite_mask], ulp_threshold=1
            )
    else:
        assert torch.allclose(output_tensor, golden_tensor, equal_nan=True, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("input_shape", [(32, 32), (1, 3, 64, 96)])
@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16)],
    ids=["bf16_to_fp32", "fp32_to_bf16"],
)
@pytest.mark.parametrize("eps", [None, 0.1])
def test_unary_logit_output_tensor_other_dtype(device, input_shape, in_dtype, out_dtype, eps):
    torch.manual_seed(0)
    in_data = torch.rand(input_shape) * 0.98 + 0.01
    input_tensor = ttnn.from_torch(in_data, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.from_torch(torch.zeros(input_shape), dtype=out_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn.logit(input_tensor, eps=eps, output_tensor=output_tensor)
    golden_tensor = ttnn.get_golden_function(ttnn.logit)(ttnn.to_torch(input_tensor).float(), eps=eps)

    assert_allclose(ttnn.to_torch(output_tensor).float(), golden_tensor, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("eps", [None, 0.25])
def test_unary_logit_streams_temporary_tiles(device, eps):
    grid = device.compute_with_storage_grid_size()
    # The temporary CB holds two tiles. Give at least one worker three tiles to exercise producer/consumer streaming.
    num_tiles = 2 * grid.x * grid.y + 1
    in_data = torch.full((1, 1, 32, 32 * num_tiles), 0.5, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.to_torch(ttnn.logit(input_tensor, eps=eps))
    golden_tensor = ttnn.get_golden_function(ttnn.logit)(in_data, eps=eps)

    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [(torch.bfloat16, ttnn.bfloat8_b)],
)
def test_unary_logical_not(device, torch_dtype, ttnn_dtype):
    input_shape = (1, 1, 32, 32)
    in_data = torch.empty(input_shape, dtype=torch_dtype).uniform_(-100, 100)
    in_data[..., ::5] = 0  # every 5th element is zero

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.logical_not(input_tensor)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.logical_not)
    golden_tensor = golden_function(in_data, device=device)
    assert torch.equal(output_tensor, golden_tensor)


@pytest.mark.parametrize("fast_and_approximate_mode", [True, False])
@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
def test_unary_mish(torch_dtype, ttnn_dtype, fast_and_approximate_mode, device):
    torch.manual_seed(0)
    in_data = torch.empty((2, 32, 64), dtype=torch_dtype).uniform_(-20, 100)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.mish(input_tensor, fast_and_approximate_mode=fast_and_approximate_mode)
    output_tensor = ttnn.to_torch(output_tensor)

    golden_function = ttnn.get_golden_function(ttnn.mish)
    golden_tensor = golden_function(in_data)
    golden_tensor = golden_tensor.to(output_tensor.dtype)
    assert_allclose(golden_tensor, output_tensor, rtol=1e-05, atol=0.008)


# Kimi K3 up-half beta.
SOFTCAP_BETA = 25.0

# Accuracy-ratio floor: softcap scales x by 1/beta and again by the Horner chain's leading
# 5.9e-3, so a normal input can drive a subnormal intermediate the SFPU flushes to zero.
SOFTCAP_FLUSH_FLOOR = 1e-30

# bf16 output rounds the polynomial's ~2.3e-3 relative error to well under half a bf16 ULP, so
# accuracy is gated in ULP (measured worst case: 0.35). bfp8_b shares one exponent per 16-element
# block, so a small element next to a large one in the same block carries tens of bf16 ULP through
# no fault of the op; that arm is gated by PCC instead, and its near-beta output lands on a coarser
# grid (hence the wider overshoot margin). Both are the dtypes Kimi K3 actually runs.
SOFTCAP_ULP = 2
SOFTCAP_BF16_PCC = 0.9999
SOFTCAP_BFP8_PCC = 0.999
# The beta bound is exact in fp32, but the pack rounds to nearest, so a beta that is not
# bf16-representable can come back up to half a bf16 ULP high. 2**-8 keeps this beta-independent.
SOFTCAP_BOUND_TOL = {ttnn.bfloat16: 2**-8, ttnn.bfloat8_b: 5e-2}


@pytest.mark.skipif(not is_blackhole(), reason="softcap is implemented for Blackhole only")
@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([100])),
        (torch.Size([4, 128, 32])),
    ),
)
@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_unary_softcap(input_shapes, ttnn_dtype, device):
    torch.manual_seed(0)
    if ttnn_dtype == ttnn.bfloat8_b:
        # bfp8_b shares one exponent per 16-element block, so the full-range stress input
        # (1e-5 .. 3e38 in a single tile) is neither representable nor a realistic activation.
        # Use a bounded range that still spans the near-linear and saturated (|x| >> beta) regions.
        in_data = torch.empty(input_shapes, dtype=torch.bfloat16).uniform_(-100.0, 100.0)
    else:
        # No range limiting: x/beta may overflow the polynomial's Horner chain to inf,
        # but the min(., 1.0) clamp that bounds tanh turns that back into exactly beta.
        in_data = create_full_range_tensor(input_shapes, torch.bfloat16)

    input_tensor = ttnn.from_torch(in_data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    tt_res = ttnn.to_torch(ttnn.softcap(input_tensor, SOFTCAP_BETA))
    golden = ttnn.get_golden_function(ttnn.softcap)(in_data, beta=SOFTCAP_BETA, device=device)

    # tanh is bounded by 1, so beta is a hard bound; an overshoot means the polynomial's
    # saturation clamp is not holding.
    max_abs = tt_res.to(torch.float32).abs().max().item()
    bound = SOFTCAP_BETA * (1.0 + SOFTCAP_BOUND_TOL[ttnn_dtype])
    assert max_abs <= bound, f"softcap overshoot: max |out| {max_abs:.4f} > bound {bound:.4f}"

    if ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(golden, tt_res, pcc=SOFTCAP_BFP8_PCC)
    else:
        assert_with_ulp(expected_result=golden, actual_result=tt_res, ulp_threshold=SOFTCAP_ULP)
        assert_with_pcc(golden, tt_res, pcc=SOFTCAP_BF16_PCC)


@pytest.mark.skipif(not is_blackhole(), reason="softcap is implemented for Blackhole only")
def test_softcap_bfloat16_full_domain(device):
    """Every representable bfloat16 value.

    The Sollya polynomial tanh carries ~2.3e-3 relative error, which is thousands of
    fp32 ULP but under half a bf16 ULP, so the bf16 output is gated in ULP. The
    subnormal-flush region is excluded and checked separately.
    """
    all_bitpatterns = torch.arange(0, 2**16, dtype=torch.int32).to(torch.uint16)
    input_tensor = all_bitpatterns.view(torch.bfloat16)

    # NaN does not propagate through min(., 1.0), so the op returns a finite value where
    # torch returns NaN. Excluded here.
    input_tensor = torch.where(torch.isnan(input_tensor), torch.zeros_like(input_tensor), input_tensor)

    tt_in = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    golden = ttnn.get_golden_function(ttnn.softcap)(input_tensor, beta=SOFTCAP_BETA, device=device)
    result = ttnn.to_torch(ttnn.softcap(tt_in, SOFTCAP_BETA))

    max_abs = result.to(torch.float32).abs().max().item()
    fd_bound = SOFTCAP_BETA * (1.0 + SOFTCAP_BOUND_TOL[ttnn.bfloat16])
    assert max_abs <= fd_bound, f"softcap overshoot: max |out| {max_abs:.4f} > bound {fd_bound:.4f}"
    assert not torch.isnan(result).any(), "finite input produced NaN"

    mask = golden.abs() > SOFTCAP_FLUSH_FLOOR
    assert_with_ulp(expected_result=golden[mask], actual_result=result[mask], ulp_threshold=SOFTCAP_ULP)
    assert_with_pcc(golden[mask], result[mask], pcc=SOFTCAP_BF16_PCC)

    tiny_max = result[~mask].to(torch.float32).abs().max().item()
    assert tiny_max <= 4.0 * SOFTCAP_FLUSH_FLOOR, f"negligible-reference region returned {tiny_max:.4e}"


@pytest.mark.skipif(not is_blackhole(), reason="softcap is implemented for Blackhole only")
def test_softcap_zero_beta_guard(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.zeros([32, 32], dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    # 1/beta is precomputed host-side, so a zero beta would reach the SFPU as inf.
    with expect_error(RuntimeError, "SOFTCAP requires a non-zero beta"):
        ttnn.softcap(input_tensor, 0.0)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ([1, 1, 32, 32], [1, 1, 64, 64]),  # 1 page in, 4 pages out: the reader runs off the input buffer
        ([1, 1, 64, 64], [1, 1, 32, 32]),  # 4 pages in, 1 page out: three quarters of the result is dropped
        ([1, 1, 32, 64], [1, 1, 64, 32]),  # same volume, different shape
        ([1, 1, 32, 32], [1, 1, 32, 96]),  # non-multiple page count
        ([2, 1, 32, 32], [1, 1, 32, 32]),  # batch dropped
    ],
)
@pytest.mark.parametrize("ttnn_function", [ttnn.exp, ttnn.relu, ttnn.sqrt])
def test_unary_preallocated_output_shape_mismatch(device, expect_error, ttnn_function, input_shape, output_shape):
    """A preallocated output whose logical shape differs from the input's must be rejected.

    The work split is sized from the output (unary_program_factory.cpp), so an oversized
    output_tensor makes the reader fetch pages past the end of the input buffer and an
    undersized one silently truncates the result.
    """
    input_tensor = ttnn.from_torch(
        torch.full(input_shape, 2.0, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    output_tensor = ttnn.from_torch(
        torch.zeros(output_shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    with expect_error(RuntimeError, "Preallocated output shape must match computed shape"):
        ttnn_function(input_tensor, output_tensor=output_tensor)


def test_unary_preallocated_output_shape_match(device):
    """The matching case still runs and still writes the caller's buffer."""
    shape = [1, 1, 32, 64]
    torch_input = torch.linspace(-2.0, 2.0, 32 * 64, dtype=torch.bfloat16).reshape(shape)

    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    result = ttnn.exp(input_tensor, output_tensor=output_tensor)

    assert list(result.shape) == shape
    assert_with_pcc(torch.exp(torch_input.float()), ttnn.to_torch(output_tensor).float(), 0.999)


@pytest.mark.parametrize("tile_shape", [(16, 32), (8, 32), (4, 32)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_unary_rejects_non_default_tile(device, expect_error, tile_shape):
    tensor = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.relu(tensor)


@pytest.mark.parametrize("tile_shape", [(16, 32), (8, 32), (4, 32)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_unary_rejects_non_default_output_tile(device, expect_error, tile_shape):
    tensor = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    output = ttnn.from_torch(
        torch.zeros((1, 1, 64, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.relu(tensor, output_tensor=output)


def test_unary_preallocated_output_shape_mismatch_program_cache_hit(device, expect_error):
    """The same mismatch must be rejected on the program-cache-hit path.

    compute_program_hash does not hash the output shape, so the mismatched call below hits the
    cache entry the matching calls created. The check lives in compute_output_specs, which every
    dispatch reaches, rather than only in the cache-miss validation.
    """
    device.enable_program_cache()

    input_tensor = ttnn.from_torch(
        torch.full([1, 1, 32, 32], 2.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    matching_output = ttnn.from_torch(
        torch.zeros([1, 1, 32, 32], dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    mismatched_output = ttnn.from_torch(
        torch.zeros([1, 1, 64, 64], dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    ttnn.exp(input_tensor, output_tensor=matching_output)
    entries = device.num_program_cache_entries()
    assert entries > 0, "the matching call should have populated the program cache"
    ttnn.exp(input_tensor, output_tensor=matching_output)
    assert device.num_program_cache_entries() == entries, "the second matching call should be a cache hit"

    with expect_error(RuntimeError, "Preallocated output shape must match computed shape"):
        ttnn.exp(input_tensor, output_tensor=mismatched_output)
    assert device.num_program_cache_entries() == entries, "the mismatched call must not compile a new program"


def test_unary_preallocated_output_shape_mismatch_program_cache_disabled(device, expect_error):
    """With the program cache off, compute_program_hash is never called, so validation is the
    only thing left that can reach the check."""
    device.disable_and_clear_program_cache()
    try:
        input_tensor = ttnn.from_torch(
            torch.full([1, 1, 32, 32], 2.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        output_tensor = ttnn.from_torch(
            torch.zeros([1, 1, 64, 64], dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )

        with expect_error(RuntimeError, "Preallocated output shape must match computed shape"):
            ttnn.exp(input_tensor, output_tensor=output_tensor)
    finally:
        device.enable_program_cache()


# The compute kernel is chosen from the first op of a chain alone. A dedicated-kernel op elsewhere in
# a chain emitted an empty init/func and was silently dropped; one in first position dropped every
# op after it (#57356). Such chains are now rejected.
@pytest.mark.parametrize(
    "chain",
    [
        [ttnn.UnaryOpType.RELU, ttnn.UnaryOpType.LOGSIGMOID],
        [ttnn.UnaryOpType.LOGSIGMOID, ttnn.UnaryOpType.RELU],
        [ttnn.UnaryOpType.RELU, ttnn.UnaryOpType.HARDSWISH],
        [ttnn.UnaryOpType.HARDSWISH, ttnn.UnaryOpType.EXP],
    ],
    ids=lambda chain: "-".join(op.name for op in chain),
)
def test_unary_chain_rejects_dedicated_kernel_op(device, chain, expect_error):
    x = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "uses a dedicated compute kernel and must be the only op in the chain"):
        ttnn.unary_chain(x, [ttnn.UnaryWithParam(op) for op in chain])


def test_unary_chain_of_generic_ops_still_runs(device):
    x = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    chain = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.NEG)]
    assert torch.equal(ttnn.to_torch(ttnn.unary_chain(tx, chain)), -torch.relu(x))


# MAC_TSS takes its scalars from op_chain[0] and needs mac_tss_kernel.cpp to fill the DST registers
# mac_tile reads, so it may lead a chain but not follow another op.
def test_unary_chain_mac_tss_position(device, expect_error):
    x = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mac = ttnn.UnaryWithParam(ttnn.UnaryOpType.MAC_TSS, 2.0, -1.0)
    relu = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)

    with expect_error(RuntimeError, "MAC_TSS uses a dedicated compute kernel and must be the first op"):
        ttnn.unary_chain(tx, [relu, mac])

    out = ttnn.to_torch(ttnn.unary_chain(tx, [mac, relu])).float()
    expected = torch.relu(x.float() * 2.0 - 1.0)
    assert torch.allclose(out, expected, rtol=1e-2, atol=1e-2), (out - expected).abs().max()


# BITCAST emits no init/func, the factory reinterprets the input CB only when it leads the chain, and the
# output dtype is taken from the chain tail, so it is only correct as the sole op in either position.
@pytest.mark.parametrize("bitcast_first", [True, False], ids=["bitcast_first", "bitcast_last"])
def test_unary_chain_rejects_bitcast_with_other_ops(device, bitcast_first, expect_error):
    x = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    bitcast = ttnn.UnaryWithParam(ttnn.UnaryOpType.BITCAST, float(ttnn.float32.value), float(ttnn.int32.value))
    relu = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
    chain = [bitcast, relu] if bitcast_first else [relu, bitcast]
    with expect_error(RuntimeError, "BITCAST cannot share a chain with other ops"):
        ttnn.unary_chain(x, chain)


@pytest.mark.parametrize("op_type", [ttnn.UnaryOpType.GELU, ttnn.UnaryOpType.ERF], ids=lambda op: op.name)
@pytest.mark.parametrize("surface", ["unary_chain", "binary_activation", "linear"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
def test_parameterless_activation_uses_accurate_mode(device, op_type, surface, dtype):
    torch.manual_seed(0)
    x = torch.empty(1, 1, 64, 128).uniform_(-5, 5)
    tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    def run(activation):
        if surface == "unary_chain":
            out = ttnn.unary_chain(tx, [activation])
        elif surface == "binary_activation":
            zeros = ttnn.from_torch(torch.zeros_like(x), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
            out = ttnn.add(tx, zeros, activations=[activation])
        else:
            eye = ttnn.from_torch(
                torch.eye(128).reshape(1, 1, 128, 128), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
            )
            out = ttnn.linear(tx, eye, activation=activation)
        return ttnn.to_torch(out)

    assert torch.equal(run(ttnn.UnaryWithParam(op_type)), run(ttnn.UnaryWithParam(op_type, 0.0)))
