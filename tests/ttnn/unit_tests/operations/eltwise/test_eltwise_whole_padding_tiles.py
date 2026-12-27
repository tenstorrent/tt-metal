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
    "where_condition": lambda a, b: ttnn.where(a, a, b),
    "where_scalar": lambda a, b: ttnn.where(b, a, 2.0),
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


@pytest.mark.parametrize("op", list(_TENSOR_OPS))
def test_batch_broadcast_of_an_operand_padded_in_the_batch(device, op):
    """The padded batch size of 2 must not be taken for the operand's own."""
    torch.manual_seed(0)
    a, b = torch.randn([4, 1, 64, 64]).bfloat16(), torch.randn([1, 1, 64, 64]).bfloat16()
    expected = ttnn.to_torch(_TENSOR_OPS[op](_plain(device, a), _plain(device, b)))
    assert_equal(expected, ttnn.to_torch(_TENSOR_OPS[op](_plain(device, a), _pad(device, b, [2, 1, 64, 64]))))


@pytest.mark.parametrize("second", ["width", "height", "scalar"])
@pytest.mark.parametrize("op", ["binary_in_place", "binary_output", "ternary_output"])
def test_output_padded_like_the_input(device, op, second):
    """An output with the same whole padding tiles as the input of its shape is written in place of a rebuild."""
    for logical_shape, padded_shape in _SHAPES:
        torch.manual_seed(0)
        a = torch.randn(logical_shape).bfloat16()
        b = _SECOND[second](a).contiguous()
        b_padded_shape = list(b.shape[:-2]) + [-(-d // 32) * 32 + 32 for d in b.shape[-2:]]
        tt_a, tt_b = _pad(device, a, padded_shape), _pad(device, b, b_padded_shape)
        output = _pad(device, torch.zeros(logical_shape).bfloat16(), padded_shape)
        if op == "ternary_output":
            expected = ttnn.where(_plain(device, a), _plain(device, a), _plain(device, b))
            ttnn.where(tt_a, tt_a, tt_b, output_tensor=output)
        else:
            expected = ttnn.subtract(_plain(device, a), _plain(device, b))
            if op == "binary_in_place":
                ttnn.subtract_(tt_a, tt_b)
                output = tt_a
            else:
                ttnn.subtract(tt_a, tt_b, output_tensor=output)
        assert_equal(ttnn.to_torch(expected), ttnn.to_torch(output))
        assert list(output.padded_shape) == padded_shape


@pytest.mark.parametrize("op", ["binary", "ternary"])
def test_output_padded_unlike_the_input_is_rejected(device, op, expect_error):
    a = torch.randn([1, 1, 64, 96]).bfloat16()
    tt_a, tt_b = _plain(device, a), _plain(device, a[..., :1].contiguous())
    output = _pad(device, torch.zeros_like(a), [1, 1, 64, 128])
    with expect_error(RuntimeError, "needs the inputs of its shape to be padded the same way"):
        if op == "binary":
            ttnn.subtract(tt_a, tt_b, output_tensor=output)
        else:
            ttnn.where(tt_a, tt_a, tt_b, output_tensor=output)
