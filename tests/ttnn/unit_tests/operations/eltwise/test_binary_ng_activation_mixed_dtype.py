# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import ttnn

pytestmark = pytest.mark.use_module_device

_DTYPE_PAIRS = [
    pytest.param(ttnn.float32, ttnn.bfloat16, id="fp32-bf16"),
    pytest.param(ttnn.bfloat16, ttnn.float32, id="bf16-fp32"),
    pytest.param(ttnn.bfloat16, ttnn.bfloat16, id="bf16-bf16"),
]
_FULL = (1, 2, 32, 96)
_SHAPES = [
    pytest.param((1, 1, 32, 288), (1, 1, 32, 288), id="nine-tiles"),
    pytest.param((1, 1, 1, 96), _FULL, id="lhs-row"),
    pytest.param(_FULL, (1, 1, 1, 96), id="rhs-row"),
    pytest.param((1, 1, 32, 1), _FULL, id="lhs-column"),
    pytest.param(_FULL, (1, 1, 32, 1), id="rhs-column"),
    pytest.param((1, 1, 1, 1), _FULL, id="lhs-scalar-tensor"),
    pytest.param(_FULL, (1, 1, 1, 1), id="rhs-scalar-tensor"),
    pytest.param((1, 1, 1, 96), (1, 1, 64, 1), id="row-column"),
    pytest.param((1, 1, 64, 1), (1, 1, 1, 96), id="column-row"),
    pytest.param((1, 1, 32, 96), _FULL, id="batch"),
]


def _one_core():
    # Force repeated chunks instead of distributing each tile onto a separate core.
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})


def _input(device, shape, dtype, offset):
    host = ((torch.arange(math.prod(shape)) * 17 + offset) % 101 - 50).float().reshape(shape) / 8
    return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _check_abs(op, a, b, side, **kwargs):
    lhs = side in ("lhs", "both")
    rhs = side in ("rhs", "both")
    reference_a = ttnn.abs(a) if lhs else a
    reference_b = (ttnn.abs(b) if isinstance(b, ttnn.Tensor) else abs(b)) if rhs else b
    grid = _one_core()
    expected = ttnn.to_torch(op(reference_a, reference_b, sub_core_grids=grid, **kwargs)).float()
    activation = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS)]
    actual = ttnn.to_torch(
        op(
            a,
            b,
            input_tensor_a_activations=activation if lhs else [],
            input_tensor_b_activations=activation if rhs else [],
            sub_core_grids=grid,
            **kwargs,
        )
    ).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("op", [ttnn.add, ttnn.multiply], ids=["add", "multiply"])
@pytest.mark.parametrize("a_dtype,b_dtype", _DTYPE_PAIRS[:2])
@pytest.mark.parametrize("side", ["lhs", "rhs", "both"])
def test_fused_abs_formats_smoke(device, op, a_dtype, b_dtype, side):
    shape = (1, 1, 32, 288)
    _check_abs(op, _input(device, shape, a_dtype, 3), _input(device, shape, b_dtype, 13), side)


# Column, scalar-tensor, and combined row/column broadcast in both directions.
@pytest.mark.parametrize("a_shape,b_shape", _SHAPES[3:9])
def test_fused_abs_broadcast_smoke(device, a_shape, b_shape):
    a = _input(device, a_shape, ttnn.bfloat16, 3)
    b = _input(device, b_shape, ttnn.bfloat16, 13)
    _check_abs(ttnn.multiply, a, b, "both")


@pytest.mark.parametrize("op", [ttnn.add, ttnn.multiply], ids=["add", "multiply"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("side", ["lhs", "rhs", "both"])
def test_fused_abs_python_scalar(device, op, dtype, side):
    _check_abs(op, _input(device, (1, 1, 32, 288), dtype, 3), -2.5, side)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("fast", [True, False], ids=["fast", "accurate"])
@pytest.mark.parametrize("side", ["lhs", "rhs", "both"])
def test_fused_abs_scalar_first(device, dtype, fast, side):
    # Noncommutative op: logical LHS is the scalar, but physical c_0 is the tensor.
    # Fast block-float subtraction uses FPU with a BF16 scalar, so its SrcA starts
    # from c_1/c_4. FP32 dispatches to SFPU even in fast mode and still loads c_0 first.
    tensor = _input(device, (1, 1, 32, 288), dtype, 3)
    reference_tensor = ttnn.to_torch(tensor).float()
    scalar = -2.5
    lhs = side in ("lhs", "both")
    rhs = side in ("rhs", "both")
    expected = (abs(scalar) if lhs else scalar) - (reference_tensor.abs() if rhs else reference_tensor)
    activation = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS)]
    actual = ttnn.to_torch(
        ttnn.subtract(
            scalar,
            tensor,
            fast_and_approximate_mode=fast,
            input_tensor_a_activations=activation if lhs else [],
            input_tensor_b_activations=activation if rhs else [],
            dtype=ttnn.bfloat16,
            sub_core_grids=_one_core(),
        )
    ).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("a_dtype,b_dtype", _DTYPE_PAIRS[:2])
@pytest.mark.parametrize("side", ["lhs", "rhs", "both"])
def test_fused_abs_sharded_multiply(device, a_dtype, b_dtype, side):
    # Nine tiles exercise complete SFPU chunks plus a remainder on one shard.
    shape = (1, 1, 32, 288)
    memory = ttnn.create_sharded_memory_config(
        shape, ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR
    )
    a = ttnn.to_memory_config(_input(device, shape, a_dtype, 3), memory)
    b = ttnn.to_memory_config(_input(device, shape, b_dtype, 13), memory)
    _check_abs(ttnn.multiply, a, b, side, memory_config=memory)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("a_shape,b_shape", _SHAPES[:5])
def test_activation_intermediate_changes_format(device, dtype, both, a_shape, b_shape):
    a = _input(device, a_shape, dtype, 3)
    b = _input(device, b_shape, dtype, 13)
    reference_a, reference_b = ttnn.to_torch(a).float(), ttnn.to_torch(b).float()
    activation = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS)] if both else []
    if both:
        reference_a, reference_b = reference_a.abs(), reference_b.abs()
    actual = ttnn.to_torch(
        ttnn.logaddexp(
            a,
            b,
            input_tensor_a_activations=activation,
            input_tensor_b_activations=activation,
            dtype=ttnn.bfloat16,
            sub_core_grids=_one_core(),
        )
    ).float()
    torch.testing.assert_close(actual, torch.logaddexp(reference_a, reference_b), rtol=0.03, atol=0.03)


# MUL_UNARY_SFPU as a fused activation on INT32 and UINT32 data (#67959). On integer data the activation runs
# mul_unary_tile_int32 / mul_unary_tile_uint32, so the product wraps mod 2^32 like the tensor-tensor multiply. Each
# case runs at several scalars on one device: only the first may compile a program, and every result must be exact.
# UnaryWithParam keeps a Python int exact, so the last scalar of each list is one float32 can't hold (#68863). It
# stores an int in int32 range as int32 and a larger one as uint32, and each type compiles its own program, so all
# the scalars of a list are in one range.
_MASK32 = 2**32 - 1
_INT_MUL_SCALARS = {
    ttnn.int32: [-7, 65537, -(2**31), 123456789],
    ttnn.uint32: [2**31 + 3, 2**31, 2**32 - 256, 2**32 - 5],
}
_INT_TORCH_DTYPE = {ttnn.int32: torch.int32, ttnn.uint32: torch.uint32}
_INT_EDGES = {
    ttnn.int32: [0, 1, -1, 2**11, 2**22, 2**23, 2**31 - 1, -(2**31), -(2**31) + 1, 46341, -46341],
    ttnn.uint32: [0, 1, 2**11, 2**22, 2**23, 2**31 - 1, 2**31, 2**32 - 1, 65536, 65535],
}
_INT_DTYPES = [pytest.param(ttnn.int32, id="int32"), pytest.param(ttnn.uint32, id="uint32")]


def _mul32(x, y):
    """x * y mod 2^32 for int64 tensors holding 32-bit words, split so no partial product leaves int64."""
    x = x & _MASK32
    y = torch.as_tensor(y, dtype=torch.int64) & _MASK32
    low = x * (y & 0xFFFF)
    high = ((x * (y >> 16)) & 0xFFFF) << 16
    return (low + high) & _MASK32


_INT_BINARY_OPS = {
    "add": (ttnn.add, lambda x, y: x + y),
    "multiply": (ttnn.multiply, _mul32),
}


def _int_input(shape, dtype, seed):
    """Full-range values as int64 words, with the kernels' chunk boundaries and the dtype limits first."""
    generator = torch.Generator().manual_seed(seed)
    low, high = (-(2**31), 2**31) if dtype == ttnn.int32 else (0, 2**32)
    values = torch.randint(low, high, shape, dtype=torch.int64, generator=generator)
    edges = torch.tensor(_INT_EDGES[dtype], dtype=torch.int64)
    values.view(-1)[: edges.numel()] = edges
    return values


def _int_to_device(device, values, dtype):
    return ttnn.from_torch(values.to(_INT_TORCH_DTYPE[dtype]), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _int_words(tensor, dtype):
    return ttnn.to_torch(tensor, dtype=_INT_TORCH_DTYPE[dtype]).to(torch.int64) & _MASK32


def _assert_words_equal(expected, actual, msg):
    expected = expected & _MASK32
    assert expected.shape == actual.shape, f"{msg}: shape {actual.shape}, expected {expected.shape}"
    mismatches = (expected != actual).nonzero()
    if mismatches.numel():
        first = tuple(mismatches[0].tolist())
        raise AssertionError(
            f"{msg}: {mismatches.shape[0]} mismatches, first at {list(first)}: "
            f"expected {expected[first].item():#010x}, got {actual[first].item():#010x}"
        )


def _check_int_scalars_reuse_program(device, scalars, run, golden):
    """run(m) and golden(m) for each scalar m: exact results, and one program for all of them."""
    device.enable_program_cache()
    device.clear_program_cache()
    entries_after_first = None
    for i, m in enumerate(scalars):
        _assert_words_equal(golden(m), run(m), f"scalar {m}")
        entries = device.num_program_cache_entries()
        if i == 0:
            entries_after_first = entries
        else:
            assert entries == entries_after_first, f"scalar {m} compiled a new program ({entries} entries)"


@pytest.mark.parametrize("dtype", _INT_DTYPES)
@pytest.mark.parametrize("op_name", _INT_BINARY_OPS.keys())
@pytest.mark.parametrize(
    "side,b_shape",
    [
        pytest.param("lhs", (1, 1, 64, 128), id="lhs-same-shape"),
        pytest.param("rhs", (1, 1, 1, 128), id="rhs-row-broadcast"),
        pytest.param("rhs", None, id="rhs-scalar"),
        pytest.param("post", None, id="post-scalar"),
    ],
)
def test_fused_mul_int(device, dtype, op_name, side, b_shape):
    ttnn_op, op = _INT_BINARY_OPS[op_name]
    a = _int_input((1, 1, 64, 128), dtype, seed=0)
    if b_shape is None:
        b = 123456789 if dtype == ttnn.int32 else 3000000000
        b_tt = b
    else:
        b = _int_input(b_shape, dtype, seed=1)
        b_tt = _int_to_device(device, b, dtype)
    a_tt = _int_to_device(device, a, dtype)
    kwarg = {"lhs": "input_tensor_a_activations", "rhs": "input_tensor_b_activations", "post": "activations"}[side]

    def run(m):
        activations = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, m)]
        return _int_words(ttnn_op(a_tt, b_tt, **{kwarg: activations}), dtype)

    def golden(m):
        b_words = torch.as_tensor(b, dtype=torch.int64)
        if side == "lhs":
            return op(_mul32(a, m), b_words)
        if side == "rhs":
            return op(a, _mul32(b_words, m))
        return _mul32(op(a, b_words), m)

    _check_int_scalars_reuse_program(device, _INT_MUL_SCALARS[dtype], run, golden)


@pytest.mark.parametrize("dtype", _INT_DTYPES)
def test_fused_mul_int_every_side(device, dtype):
    """Integer multiplies on all three sides, with an ADD_UNARY_SFPU before the lhs one: four runtime scalars,
    each of which must reach its own activation on every cache hit."""
    ttnn_op, op = _INT_BINARY_OPS["multiply"]
    a = _int_input((1, 2, 64, 128), dtype, seed=2)
    b = _int_input((1, 1, 1, 128), dtype, seed=3)
    a_tt, b_tt = _int_to_device(device, a, dtype), _int_to_device(device, b, dtype)
    offset = -12345 if dtype == ttnn.int32 else 12345
    lhs_scalars = _INT_MUL_SCALARS[dtype]
    rhs_scalars = lhs_scalars[1:] + lhs_scalars[:1]
    post_scalars = lhs_scalars[2:] + lhs_scalars[:2]

    def P(op_type, value):
        return ttnn.UnaryWithParam(op_type, value)

    def run(scalars):
        lhs_m, rhs_m, post_m = scalars
        out = ttnn_op(
            a_tt,
            b_tt,
            input_tensor_a_activations=[
                P(ttnn.UnaryOpType.ADD_UNARY_SFPU, offset),
                P(ttnn.UnaryOpType.MUL_UNARY_SFPU, lhs_m),
            ],
            input_tensor_b_activations=[P(ttnn.UnaryOpType.MUL_UNARY_SFPU, rhs_m)],
            activations=[P(ttnn.UnaryOpType.MUL_UNARY_SFPU, post_m)],
        )
        return _int_words(out, dtype)

    def golden(scalars):
        lhs_m, rhs_m, post_m = scalars
        return _mul32(op(_mul32(a + offset, lhs_m), _mul32(b, rhs_m)), post_m)

    _check_int_scalars_reuse_program(device, list(zip(lhs_scalars, rhs_scalars, post_scalars)), run, golden)
