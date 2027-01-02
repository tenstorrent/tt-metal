# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Eltwise ops on TILE tensors whose padded shape has whole tiles past the tile-rounded logical
shape (https://github.com/tenstorrent/tt-metal/issues/65486). tilize_with_val_padding makes one
when asked for a larger padded shape. Each op must give bit-identical results to the same op on a
tensor made from the same logical values with the default padding. The data movement ops are
covered in tests/ttnn/unit_tests/operations/data_movement/test_whole_padding_tiles.py.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal

pytestmark = pytest.mark.use_module_device

# (logical shape, padded shape): extra tile columns, extra tile rows, both with a partial last
# tile, padding in every tile dim of a rank-4 batch, rank 3, padding in an outer dim, and rank 5.
_SHAPES = [
    ([1, 1, 64, 96], [1, 1, 64, 128]),
    ([1, 1, 64, 96], [1, 1, 128, 96]),
    ([1, 1, 50, 70], [1, 1, 96, 128]),
    ([2, 3, 64, 64], [2, 3, 96, 96]),
    ([3, 40, 72], [3, 64, 128]),
    ([1, 2, 64, 64], [2, 2, 64, 64]),
    ([2, 2, 1, 64, 96], [2, 2, 1, 64, 128]),
]

_PAD_VALUE = 7.0

_OPS = {
    "typecast": lambda t: ttnn.typecast(t, ttnn.float32),
    "add_scalar": lambda t: ttnn.add(t, 1.0),
    "rsub_scalar": lambda t: ttnn.rsub(t, 2.0),
    "where_scalar": lambda t: ttnn.where(ttnn.gtz(t), t, 0.0),
}


@pytest.mark.parametrize("op", list(_OPS))
@pytest.mark.parametrize("logical_shape, padded_shape", _SHAPES, ids=[str(p) for _, p in _SHAPES])
def test_whole_padding_tiles(device, op, logical_shape, padded_shape):
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(padded.padded_shape) == padded_shape
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(_OPS[op](plain))
    result = ttnn.to_torch(_OPS[op](padded))
    assert_equal(expected, result)


def _pad(device, x, padded_shape):
    row_major = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    return ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)


def _plain(device, x):
    return ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)


# The part of the first operand's shape that the second one keeps, broadcast over the rest.
_SECOND = {
    "same": lambda x: x * 1.5,
    "width": lambda x: x[..., :1],
    "height": lambda x: x[..., :1, :],
    "scalar": lambda x: x[..., :1, :1],
}

_TENSOR_OPS = {
    "subtract": lambda a, b: ttnn.subtract(a, b),
    "isclose": lambda a, b: ttnn.isclose(a, b),
    # relu leaves zeros in the predicate, so both branches are taken.
    "where": lambda a, b: ttnn.where(ttnn.relu(a), a, b),
    "where_false": lambda a, b: ttnn.where(ttnn.relu(b), 2.0, a),
    "addcmul": lambda a, b: ttnn.addcmul(a, a, b, value=0.5),
    "lerp": lambda a, b: ttnn.lerp(a, b, 0.25),
}


@pytest.mark.parametrize("padded_operand", ["first", "second", "both"])
@pytest.mark.parametrize("second", list(_SECOND))
@pytest.mark.parametrize("op", list(_TENSOR_OPS))
def test_tensor_operands(device, op, second, padded_operand):
    for logical_shape, padded_shape in _SHAPES:
        torch.manual_seed(0)
        a = torch.randn(logical_shape).bfloat16()
        b = _SECOND[second](a).contiguous()
        # One more tile than b needs in H and in W.
        b_padded_shape = list(b.shape[:-2]) + [-(-d // 32) * 32 + 32 for d in b.shape[-2:]]
        tt_a = _plain(device, a) if padded_operand == "second" else _pad(device, a, padded_shape)
        tt_b = _plain(device, b) if padded_operand == "first" else _pad(device, b, b_padded_shape)
        expected = ttnn.to_torch(_TENSOR_OPS[op](_plain(device, a), _plain(device, b)))
        assert_equal(expected, ttnn.to_torch(_TENSOR_OPS[op](tt_a, tt_b)))


def _run_into(op, a, b, output):
    if op == "ternary":
        ttnn.where(ttnn.relu(a), a, b, output_tensor=output)
    else:
        ttnn.subtract(a, b, output_tensor=output)
    return output


@pytest.mark.parametrize("op", list(_TENSOR_OPS))
@pytest.mark.parametrize("padded_shape", [[2, 1, 64, 64], [1, 1, 64, 96], [1, 1, 96, 64]], ids=str)
def test_batch_broadcast(device, op, padded_shape):
    """A broadcast of the batch only. A padded batch size must not be taken for the operand's own."""
    torch.manual_seed(0)
    a, b = torch.randn([4, 1, 64, 64]).bfloat16(), torch.randn([1, 1, 64, 64]).bfloat16()
    expected = ttnn.to_torch(_TENSOR_OPS[op](_plain(device, a), _plain(device, b)))
    assert_equal(expected, ttnn.to_torch(_TENSOR_OPS[op](_plain(device, a), _pad(device, b, padded_shape))))


@pytest.mark.parametrize("padded_inputs", [False, True], ids=["plain_inputs", "padded_inputs"])
@pytest.mark.parametrize("second", list(_SECOND) + ["batch"])
@pytest.mark.parametrize("op", ["binary", "ternary"])
def test_padded_output(device, op, second, padded_inputs):
    """A preallocated output with whole padding tiles keeps its padded shape and gets the right values, whether or not
    the inputs are padded."""
    for logical_shape, padded_shape in _SHAPES:
        torch.manual_seed(0)
        a = torch.randn(logical_shape).bfloat16()
        b = (a[:1] * 1.5 if second == "batch" else _SECOND[second](a)).contiguous()
        b_padded_shape = list(b.shape[:-2]) + [-(-d // 32) * 32 + 32 for d in b.shape[-2:]]
        tt_a = _pad(device, a, padded_shape) if padded_inputs else _plain(device, a)
        tt_b = _pad(device, b, b_padded_shape) if padded_inputs else _plain(device, b)
        zeros = torch.zeros(logical_shape).bfloat16()
        expected = _run_into(op, _plain(device, a), _plain(device, b), _plain(device, zeros))
        output = _run_into(op, tt_a, tt_b, _pad(device, zeros, padded_shape))
        assert_equal(ttnn.to_torch(expected), ttnn.to_torch(output))
        assert list(output.padded_shape) == padded_shape


@pytest.mark.parametrize("op", ["binary", "ternary"])
def test_output_and_operands_padded_alike_need_no_temporary(device, op):
    """Everything on one grid: the op writes the output itself, in one program."""
    torch.manual_seed(0)
    a, b = torch.randn([2, 1, 64, 96]).bfloat16(), torch.randn([2, 1, 64, 96]).bfloat16()
    c = (a > 0).bfloat16()
    padded_shape = [2, 1, 96, 128]
    tt_a, tt_b, tt_c = (_pad(device, t, padded_shape) for t in (a, b, c))
    output = _pad(device, torch.zeros_like(a), padded_shape)
    device.clear_program_cache()
    if op == "binary":
        ttnn.subtract(tt_a, tt_b, output_tensor=output)
    else:
        ttnn.where(tt_c, tt_a, tt_b, output_tensor=output)
    assert device.num_program_cache_entries() == 1
    if op == "binary":
        expected = ttnn.subtract(_plain(device, a), _plain(device, b))
    else:
        expected = ttnn.where(_plain(device, c), _plain(device, a), _plain(device, b))
    assert_equal(ttnn.to_torch(expected), ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint8, ttnn.int32], ids=str)
def test_padded_output_dtypes(device, dtype):
    """The result reaches the padded output in every dtype, including those that pad does not take."""
    torch.manual_seed(0)
    integer = dtype in (ttnn.uint8, ttnn.int32)
    a = torch.randint(0, 100, [2, 1, 64, 96], dtype=torch.int32) if integer else torch.randn([2, 1, 64, 96]).bfloat16()
    b = a[..., :1].contiguous()
    in_dtype = dtype if integer else ttnn.bfloat16

    def tile(t, dt):
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)

    # A row-major tensor cannot hold a block float, so the padded output is cast from a tensor that can be tilized.
    wide = ttnn.int32 if integer else ttnn.bfloat16
    zeros = ttnn.from_torch(torch.zeros_like(a), dtype=wide, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output = ttnn.tilize_with_val_padding(zeros, ttnn.Shape([2, 1, 64, 128]), 0)
    output = output if dtype == wide else ttnn.typecast(output, dtype)
    assert list(output.padded_shape) == [2, 1, 64, 128]

    plain_output = tile(torch.zeros_like(a), dtype)
    ttnn.add(tile(a, in_dtype), tile(b, in_dtype), output_tensor=plain_output)
    ttnn.add(tile(a, in_dtype), tile(b, in_dtype), output_tensor=output)
    assert_equal(ttnn.to_torch(plain_output), ttnn.to_torch(output))
    assert ttnn.to_torch(output).float().abs().sum() > 0


@pytest.mark.parametrize("second", ["width", "height", "scalar"])
def test_binary_in_place(device, second):
    for logical_shape, padded_shape in _SHAPES:
        torch.manual_seed(0)
        a = torch.randn(logical_shape).bfloat16()
        b = _SECOND[second](a).contiguous()
        tt_a, tt_b = _pad(device, a, padded_shape), _plain(device, b)
        ttnn.subtract_(tt_a, tt_b)
        assert_equal(ttnn.to_torch(ttnn.subtract(_plain(device, a), tt_b)), ttnn.to_torch(tt_a))
        assert list(tt_a.padded_shape) == padded_shape


@pytest.mark.parametrize("op", ["binary", "ternary"])
def test_padded_output_rejects_sub_core_grids(device, op, expect_error):
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    a = torch.randn([1, 1, 64, 96]).bfloat16()
    tt_a, tt_b = _plain(device, a), _plain(device, a[..., :1].contiguous())
    output = _pad(device, torch.zeros_like(a), [1, 1, 64, 128])
    with expect_error(RuntimeError, "is not supported with sub_core_grids"):
        if op == "binary":
            ttnn.subtract(tt_a, tt_b, output_tensor=output, sub_core_grids=cores)
        else:
            ttnn.where(tt_a, tt_a, tt_b, output_tensor=output, sub_core_grids=cores)
