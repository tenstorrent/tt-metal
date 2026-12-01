# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import functools

import torch
import pytest
import ttnn

from tests.ttnn.utils_for_testing import tt_dtype_to_torch_dtype

pytestmark = pytest.mark.use_module_device

TENSOR_SHAPE = (1, 1, 32, 32)
UNSUPPORTED_DTYPE_ERROR = r"not supported for binary operation"
MIXED_DTYPE_ERROR = r"Mixed dtype is not supported for binary operation"
_ISCLOSE = functools.partial(ttnn.isclose, rtol=1e-5, atol=1e-8, equal_nan=False)


def _make_binary_tensors(device, dtype, shape=TENSOR_SHAPE):
    torch_dtype = tt_dtype_to_torch_dtype[dtype]
    torch_a = torch.ones(shape, dtype=torch_dtype)
    torch_b = torch.ones(shape, dtype=torch_dtype) * 2

    tensor_a = ttnn.from_torch(
        torch_a,
        dtype=dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tensor_b = ttnn.from_torch(
        torch_b,
        dtype=dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return tensor_a, tensor_b


def _make_mixed_binary_tensors(device, dtype_a, dtype_b, shape=TENSOR_SHAPE):
    torch_dtype_a = tt_dtype_to_torch_dtype[dtype_a]
    torch_dtype_b = tt_dtype_to_torch_dtype[dtype_b]
    torch_a = torch.ones(shape, dtype=torch_dtype_a)
    torch_b = torch.ones(shape, dtype=torch_dtype_b) * 2

    tensor_a = ttnn.from_torch(
        torch_a,
        dtype=dtype_a,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tensor_b = ttnn.from_torch(
        torch_b,
        dtype=dtype_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return tensor_a, tensor_b


# Parametric matrix: representative ops per dtype_sets bucket in binary_op_dtype_policy.cpp.
@pytest.mark.parametrize(
    "op, dtype",
    [
        # arithmetic_fpu
        pytest.param(ttnn.add, ttnn.uint8, id="arithmetic_fpu_add_uint8"),
        pytest.param(ttnn.mul, ttnn.uint8, id="arithmetic_fpu_mul_uint8"),
        pytest.param(ttnn.add, ttnn.int8, id="arithmetic_fpu_add_int8"),
        pytest.param(ttnn.mul, ttnn.int8, id="arithmetic_fpu_mul_int8"),
        # int32_only (GCD, LCM, DIV_FLOOR, DIV_TRUNC)
        pytest.param(ttnn.gcd, ttnn.uint8, id="int32_only_gcd_uint8"),
        pytest.param(ttnn.gcd, ttnn.uint16, id="int32_only_gcd_uint16"),
        pytest.param(ttnn.gcd, ttnn.bfloat16, id="int32_only_gcd_bfloat16"),
        pytest.param(ttnn.lcm, ttnn.bfloat16, id="int32_only_lcm_bfloat16"),
        # exp_dependent
        pytest.param(ttnn.logaddexp, ttnn.int32, id="exp_dependent_logaddexp_int32"),
        pytest.param(ttnn.logaddexp2, ttnn.uint32, id="exp_dependent_logaddexp2_uint32"),
        pytest.param(ttnn.ldexp, ttnn.int32, id="exp_dependent_ldexp_int32"),
        pytest.param(ttnn.bias_gelu, ttnn.uint16, id="exp_dependent_bias_gelu_uint16"),
        # float_only (POWER, XLOGY, ATAN2, HYPOT, QUANT)
        pytest.param(ttnn.pow, ttnn.int32, id="float_only_pow_int32"),
        pytest.param(ttnn.pow, ttnn.uint32, id="float_only_pow_uint32"),
        pytest.param(ttnn.xlogy, ttnn.uint32, id="float_only_xlogy_uint32"),
        pytest.param(ttnn.atan2, ttnn.int32, id="float_only_atan2_int32"),
        pytest.param(ttnn.hypot, ttnn.uint16, id="float_only_hypot_uint16"),
        pytest.param(ttnn.hypot, ttnn.int32, id="float_only_hypot_int32"),
        # div_remainder_fmod
        pytest.param(ttnn.div, ttnn.uint16, id="div_remainder_div_uint16"),
        pytest.param(ttnn.remainder, ttnn.uint16, id="div_remainder_remainder_uint16"),
        pytest.param(ttnn.fmod, ttnn.uint32, id="div_remainder_fmod_uint32"),
        # bitwise_shift
        pytest.param(ttnn.bitwise_and, ttnn.bfloat16, id="bitwise_bitwise_and_bfloat16"),
        pytest.param(ttnn.bitwise_or, ttnn.float32, id="bitwise_bitwise_or_float32"),
        pytest.param(ttnn.bitwise_left_shift, ttnn.bfloat16, id="bitwise_bitwise_left_shift_bfloat16"),
        pytest.param(ttnn.bitwise_right_shift, ttnn.bfloat16, id="bitwise_bitwise_right_shift_bfloat16"),
        # maximum_minimum
        pytest.param(ttnn.maximum, ttnn.uint16, id="max_min_maximum_uint16"),
        pytest.param(ttnn.minimum, ttnn.uint8, id="max_min_minimum_uint8"),
        # logical_right_shift
        pytest.param(ttnn.logical_right_shift, ttnn.uint16, id="logical_right_shift_uint16"),
        # isclose (float + int32 via typecast; unsigned ints not supported)
        pytest.param(_ISCLOSE, ttnn.uint16, id="isclose_uint16"),
        pytest.param(_ISCLOSE, ttnn.uint32, id="isclose_uint32"),
    ],
)
def test_binary_unsupported_input_dtype_rejected(device, expect_error, op, dtype):
    tensor_a, tensor_b = _make_binary_tensors(device, dtype)
    with expect_error(RuntimeError, UNSUPPORTED_DTYPE_ERROR):
        op(tensor_a, tensor_b)


# Mixed float-family dtypes (BFLOAT16 / BFLOAT8_B / BFLOAT4_B / FLOAT32) on binary_ng compute ops
# that support mixing (see supports_mixed_float_inputs). fp32 mixes are allowed because the factory
# enables fp32 dest accumulation when any operand is fp32; SFPU-only ops like POWER still reject mixes.
@pytest.mark.parametrize(
    "op, dtype_a, dtype_b",
    [
        pytest.param(ttnn.add, ttnn.bfloat8_b, ttnn.bfloat16, id="add_bf8_bfloat16"),
        pytest.param(ttnn.add, ttnn.bfloat16, ttnn.bfloat8_b, id="add_bfloat16_bf8"),
        pytest.param(ttnn.subtract, ttnn.bfloat8_b, ttnn.bfloat16, id="subtract_bf8_bfloat16"),
        pytest.param(ttnn.mul, ttnn.bfloat16, ttnn.bfloat8_b, id="mul_bfloat16_bf8"),
        pytest.param(ttnn.eq, ttnn.bfloat8_b, ttnn.bfloat16, id="eq_bf8_bfloat16"),
        pytest.param(ttnn.div, ttnn.bfloat16, ttnn.bfloat8_b, id="div_bfloat16_bf8"),
        pytest.param(ttnn.add, ttnn.float32, ttnn.bfloat16, id="add_float32_bfloat16"),
        pytest.param(ttnn.subtract, ttnn.float32, ttnn.bfloat16, id="subtract_float32_bfloat16"),
        pytest.param(ttnn.subtract, ttnn.bfloat16, ttnn.float32, id="subtract_bfloat16_float32"),
        pytest.param(ttnn.mul, ttnn.float32, ttnn.bfloat16, id="mul_float32_bfloat16"),
        pytest.param(ttnn.mul, ttnn.bfloat16, ttnn.float32, id="mul_bfloat16_float32"),
        pytest.param(ttnn.add, ttnn.float32, ttnn.bfloat8_b, id="add_float32_bf8"),
        pytest.param(ttnn.div, ttnn.bfloat16, ttnn.float32, id="div_bfloat16_float32"),
        pytest.param(ttnn.div, ttnn.float32, ttnn.bfloat16, id="div_float32_bfloat16"),
    ],
)
def test_binary_mixed_float_allowed(device, op, dtype_a, dtype_b):
    tensor_a, tensor_b = _make_mixed_binary_tensors(device, dtype_a, dtype_b)
    op(tensor_a, tensor_b)


# DIV/MUL promote a 32-bit-integer operand to the float operand's precision before reaching
# the device op, so these mixes are accepted rather than rejected as a dtype mismatch.
@pytest.mark.parametrize(
    "op, dtype_a, dtype_b",
    [
        pytest.param(ttnn.div, ttnn.int32, ttnn.float32, id="div_int32_float32"),
        pytest.param(ttnn.div, ttnn.bfloat16, ttnn.uint32, id="div_bfloat16_uint32"),
        pytest.param(ttnn.div, ttnn.uint32, ttnn.bfloat16, id="div_uint32_bfloat16"),
        pytest.param(ttnn.mul, ttnn.int32, ttnn.bfloat16, id="mul_int32_bfloat16"),
        pytest.param(ttnn.mul, ttnn.float32, ttnn.uint32, id="mul_float32_uint32"),
    ],
)
def test_binary_div_mul_int_float_promoted_allowed(device, op, dtype_a, dtype_b):
    tensor_a, tensor_b = _make_mixed_binary_tensors(device, dtype_a, dtype_b)
    op(tensor_a, tensor_b)


# isclose: float32 ↔ bfloat16 is the only allowed mixed-dtype pair.
@pytest.mark.parametrize(
    "dtype_a, dtype_b",
    [
        pytest.param(ttnn.float32, ttnn.bfloat16, id="isclose_float32_bfloat16"),
        pytest.param(ttnn.bfloat16, ttnn.float32, id="isclose_bfloat16_float32"),
    ],
)
def test_isclose_mixed_float32_bfloat16_allowed(device, dtype_a, dtype_b):
    tensor_a, tensor_b = _make_mixed_binary_tensors(device, dtype_a, dtype_b)
    _ISCLOSE(tensor_a, tensor_b)


# Mixed-dtype pairs where each dtype is individually supported for the op.
@pytest.mark.parametrize(
    "op, dtype_a, dtype_b",
    [
        # arithmetic_fpu: int32 + uint32
        pytest.param(ttnn.add, ttnn.int32, ttnn.uint32, id="add_int32_uint32"),
        pytest.param(ttnn.mul, ttnn.int32, ttnn.uint32, id="mul_int32_uint32"),
        pytest.param(ttnn.subtract, ttnn.uint32, ttnn.int32, id="subtract_uint32_int32"),
        # arithmetic_fpu: int32 + uint16
        pytest.param(ttnn.add, ttnn.int32, ttnn.uint16, id="add_int32_uint16"),
        pytest.param(ttnn.mul, ttnn.uint16, ttnn.int32, id="mul_uint16_int32"),
        # arithmetic_fpu: uint32 + uint16
        pytest.param(ttnn.add, ttnn.uint32, ttnn.uint16, id="add_uint32_uint16"),
        # arithmetic_fpu: float + int (int is outside the float family, so the mix is rejected)
        pytest.param(ttnn.add, ttnn.bfloat16, ttnn.int32, id="add_bfloat16_int32"),
        # float_only: POWER is SFPU-only, so even float-family mixes are rejected
        pytest.param(ttnn.pow, ttnn.float32, ttnn.bfloat16, id="pow_float32_bfloat16"),
        pytest.param(ttnn.pow, ttnn.bfloat16, ttnn.float32, id="pow_bfloat16_float32"),
        pytest.param(ttnn.pow, ttnn.bfloat16, ttnn.bfloat8_b, id="pow_bfloat16_bf8"),
        pytest.param(ttnn.maximum, ttnn.bfloat16, ttnn.bfloat8_b, id="maximum_bfloat16_bf8"),
        # maximum_minimum
        pytest.param(ttnn.maximum, ttnn.int32, ttnn.uint32, id="maximum_int32_uint32"),
        pytest.param(ttnn.minimum, ttnn.uint32, ttnn.int32, id="minimum_uint32_int32"),
        # bitwise_shift
        pytest.param(ttnn.bitwise_left_shift, ttnn.int32, ttnn.uint32, id="bitwise_left_shift_int32_uint32"),
        pytest.param(ttnn.bitwise_right_shift, ttnn.uint32, ttnn.uint16, id="bitwise_right_shift_uint32_uint16"),
        # logical_right_shift
        pytest.param(ttnn.logical_right_shift, ttnn.int32, ttnn.uint32, id="logical_right_shift_int32_uint32"),
    ],
)
def test_binary_mixed_dtype_rejected(device, expect_error, op, dtype_a, dtype_b):
    """Each operand uses a supported dtype, but the mix is rejected: the pair is not a
    float-family mix on an op that supports mixing. See binary_op_utils.cpp for the
    full set of mixed-dtype exceptions."""
    tensor_a, tensor_b = _make_mixed_binary_tensors(device, dtype_a, dtype_b)
    with expect_error(RuntimeError, MIXED_DTYPE_ERROR):
        op(tensor_a, tensor_b)


@pytest.mark.parametrize("operand", ["a", "b", "output"])
@pytest.mark.parametrize("tile_shape", [(16, 32), (32, 16), (16, 16)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_binary_rejects_non_default_tile(device, expect_error, operand, tile_shape):
    """The circular buffers are sized for a 32x32 tile, so a smaller tile would be read past its pages."""
    torch_input = torch.rand(TENSOR_SHAPE, dtype=torch.bfloat16)

    def to_device(tile=None):
        return ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=tile, device=device)

    small_tile = ttnn.Tile(tile_shape)
    tensor_a = to_device(small_tile if operand == "a" else None)
    tensor_b = to_device(small_tile if operand == "b" else None)
    output = to_device(small_tile) if operand == "output" else None
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.add(tensor_a, tensor_b, output_tensor=output)


@pytest.mark.parametrize("tile_shape", [(16, 32), (32, 16), (16, 16)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_binary_scalar_rejects_non_default_tile(device, expect_error, tile_shape):
    """The tensor-scalar path reaches the same 32x32 circular buffers through input A."""
    tensor_a = ttnn.from_torch(
        torch.rand(TENSOR_SHAPE, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.add(tensor_a, 2.0)


def test_binary_rejects_non_default_output_tile_on_cache_hit(device, expect_error):
    """The program hash ignores the preallocated output's tile, so the check must also run on a cache hit."""
    torch_input = torch.rand(TENSOR_SHAPE, dtype=torch.bfloat16)

    def to_device(tile=None):
        return ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=tile, device=device)

    tensor_a, tensor_b = to_device(), to_device()
    ttnn.add(tensor_a, tensor_b, output_tensor=to_device())
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.add(tensor_a, tensor_b, output_tensor=to_device(ttnn.Tile((16, 32))))


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b, **k: ttnn.add(a, b, **k),
        lambda a, b, **k: ttnn.subtract(a, b, **k),
        lambda a, b, **k: ttnn.multiply(a, b, **k),
        lambda a, b, **k: ttnn.maximum(a, b, **k),
        lambda a, b, **k: ttnn.add(a, 2.0, **k),
    ],
    ids=["add", "subtract", "multiply", "maximum", "add_scalar"],
)
@pytest.mark.parametrize("shape", [(1, 1, 64, 96), (1, 1, 33, 40)])
def test_binary_rejects_row_major_output_for_tile_inputs(device, op, shape, expect_error):
    torch_a = torch.randn(shape, dtype=torch.bfloat16)
    torch_b = torch.rand(shape, dtype=torch.bfloat16) + 0.5
    a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "Preallocated output tensor layout"):
        op(a, b, output_tensor=out)
