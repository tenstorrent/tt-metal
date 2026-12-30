# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Regular ttnn unary and ternary eltwise ops on MX (OCP microscaling) tensors on Quasar.

Unary: the SFPU chain unpacks MX to Float16_b, runs the bfloat16 kernel text in Dest and packs back to the input's MX
format, so an MX input gives an MX output of the same dtype (or BFLOAT16 through a preallocated output). ttnn.logit
keeps an intermediate buffer in the operand format, so it runs in bfloat16 and is packed back to MX. On a shape with
implicit tile padding the chain is evaluated into bfloat16 and the padding is zeroed before the MX pack: what the op
leaves there (exp gives 1, reciprocal inf) would otherwise set the scale of the MX blocks it shares with real
elements. Refused: lgamma, logical_not and the integer ops.

Ternary (where / lerp / addcmul / addcdiv / mac): MX with equal shapes or a broadcast over the outer dims, MX mixed
with BFLOAT16 only. Refused: a row / column / scalar broadcast (done by the reader on raw tile bytes), a 32-bit
operand beside MX, addcdiv over implicit tile padding.
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)

SHAPE = (1, 1, 64, 64)
PADDED_SHAPE = (1, 1, 48, 40)  # implicit tile padding in H and W
DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxfp4]
TWO_DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8]


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _randn(shape=SHAPE):
    return torch.randn(shape)


def _positive(shape=SHAPE):
    return torch.rand(shape) * 3.0 + 0.5


# name -> (ttnn op, torch golden, input generator)
_UNARY = {
    "relu": (ttnn.relu, torch.relu, _randn),
    "neg": (ttnn.neg, torch.neg, _randn),
    "abs": (ttnn.abs, torch.abs, _randn),
    "exp": (ttnn.exp, torch.exp, _randn),
    "sigmoid": (ttnn.sigmoid, torch.sigmoid, _randn),
    "gelu": (ttnn.gelu, torch.nn.functional.gelu, _randn),
    "sqrt": (ttnn.sqrt, torch.sqrt, _positive),
}

_UNARY_CASES = [(op, dtype) for op in _UNARY for dtype in TWO_DTYPES] + [
    (op, ttnn.mxfp4) for op in ("relu", "neg", "abs")
]


@pytest.mark.parametrize("op, dtype", _UNARY_CASES, ids=lambda v: v if isinstance(v, str) else str(v).split(".")[-1])
def test_unary_mx(device, op, dtype):
    torch.manual_seed(0)
    tt_op, torch_op, make = _UNARY[op]
    x = make()
    out = tt_op(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch_op(mx_round_trip(x, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_unary_mx_tile_padding(device, dtype):
    """An op that is finite at zero runs on a shape with implicit tile padding."""
    torch.manual_seed(0)
    x = _randn(PADDED_SHAPE)
    out = ttnn.relu(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch.relu(mx_round_trip(x, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_unary_mx_to_bf16_output(device):
    """A preallocated BFLOAT16 output: the packer writes bfloat16 from the decoded MX values."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    x = _randn()
    output = to_device(device, torch.zeros(SHAPE), ttnn.bfloat16)
    out = ttnn.relu(to_device(device, x, dtype), output_tensor=output)
    assert out.dtype == ttnn.bfloat16
    check(torch.relu(mx_round_trip(x, dtype)), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("op", ["reciprocal", "sigmoid", "exp"])
def test_unary_mx_tile_padding_not_zero_preserving(device, op):
    """f(0) != 0, or inf, in the tile padding: the padding is zeroed before the MX pack."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    x = (_positive if op == "reciprocal" else _randn)(PADDED_SHAPE)
    out = getattr(ttnn, op)(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(getattr(torch, op)(mx_round_trip(x, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_unary_mx_exp_small_values_beside_tile_padding(device, dtype):
    """exp(-8) is 3.4e-4 and exp of the zero padding is 1. Left in the padding, the 1 sets the scale of the MX blocks
    that hold column 16, and an MXINT8 pack then rounds that column to zero."""
    x = torch.full((1, 1, 32, 17), -8.0)
    out = ttnn.exp(to_device(device, x, dtype))
    assert out.dtype == dtype
    got = ttnn.to_torch(out).to(torch.float32)
    golden = mx_round_trip(torch.exp(mx_round_trip(x, dtype)), dtype)
    assert float(golden.min()) > 0.0
    torch.testing.assert_close(got, golden, rtol=0.05, atol=0.0)


def test_unary_mx_reciprocal_tile_aligned(device):
    """The same op on a tile-aligned shape has no padding and runs."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    x = _positive()
    out = ttnn.reciprocal(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch.reciprocal(mx_round_trip(x, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("op", ["lgamma", "logical_not"])
def test_unary_mx_refuses_op(device, op, expect_error):
    x = _positive()
    with expect_error(RuntimeError, "does not support an MX operand"):
        getattr(ttnn, op)(to_device(device, x, ttnn.mxfp8_e4m3))


# ---------------------------------------------------------------------------------------------------------------------
# Ternary
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_where_mx(device, dtype):
    """BFLOAT16 predicate, MX values, MX result."""
    torch.manual_seed(0)
    predicate = (torch.rand(SHAPE) > 0.5).to(torch.float32)
    a, b = _randn(), _randn()
    tt_predicate = to_device(device, predicate, ttnn.bfloat16)
    out = ttnn.where(tt_predicate, to_device(device, a, dtype), to_device(device, b, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch.where(predicate.bool(), mx_round_trip(a, dtype), mx_round_trip(b, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_where_mx_outer_broadcast(device):
    """A broadcast over an outer dim moves whole tiles."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    predicate = (torch.rand(SHAPE) > 0.5).to(torch.float32)
    a, b = _randn((1, 2, 64, 64)), _randn((1, 2, 64, 64))
    tt_predicate = to_device(device, predicate, ttnn.bfloat16)
    out = ttnn.where(tt_predicate, to_device(device, a, dtype), to_device(device, b, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch.where(predicate.bool(), mx_round_trip(a, dtype), mx_round_trip(b, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_lerp_mx_tensor_weight(device, dtype):
    torch.manual_seed(0)
    a, b, w = _randn(), _randn(), torch.rand(SHAPE)
    out = ttnn.lerp(to_device(device, a, dtype), to_device(device, b, dtype), to_device(device, w, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(torch.lerp(mx_round_trip(a, dtype), mx_round_trip(b, dtype), mx_round_trip(w, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_lerp_mx_scalar_weight(device):
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    a, b = _randn(), _randn()
    out = ttnn.lerp(to_device(device, a, dtype), to_device(device, b, dtype), 0.25)
    assert out.dtype == dtype
    golden = mx_round_trip(torch.lerp(mx_round_trip(a, dtype), mx_round_trip(b, dtype), 0.25), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_addcmul_mx(device, dtype):
    torch.manual_seed(0)
    a, b, c = _randn(), _randn(), _randn()
    out = ttnn.addcmul(to_device(device, a, dtype), to_device(device, b, dtype), to_device(device, c, dtype), value=0.5)
    assert out.dtype == dtype
    golden = mx_round_trip(
        torch.addcmul(mx_round_trip(a, dtype), mx_round_trip(b, dtype), mx_round_trip(c, dtype), value=0.5), dtype
    )
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_addcdiv_mx(device):
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    a, b, c = _randn(), _randn(), _positive()
    out = ttnn.addcdiv(to_device(device, a, dtype), to_device(device, b, dtype), to_device(device, c, dtype), value=0.5)
    assert out.dtype == dtype
    golden = mx_round_trip(
        torch.addcdiv(mx_round_trip(a, dtype), mx_round_trip(b, dtype), mx_round_trip(c, dtype), value=0.5), dtype
    )
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_mac_mx(device):
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    a, b, c = _randn(), _randn(), _randn()
    out = ttnn.mac(to_device(device, a, dtype), to_device(device, b, dtype), to_device(device, c, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(mx_round_trip(a, dtype) * mx_round_trip(b, dtype) + mx_round_trip(c, dtype), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_ternary_mx_refuses_subtile_broadcast(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    predicate = (torch.rand(SHAPE) > 0.5).to(torch.float32)
    a, row = _randn(), _randn((1, 1, 1, 64))
    tt_predicate = to_device(device, predicate, ttnn.bfloat16)
    with expect_error(RuntimeError, "no broadcast inside a tile"):
        ttnn.where(tt_predicate, to_device(device, a, dtype), to_device(device, row, dtype))


def test_ternary_mx_refuses_float32_operand(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    predicate = (torch.rand(SHAPE) > 0.5).to(torch.float32)
    a, b = _randn(), _randn()
    with expect_error(RuntimeError, "pairs only with the same MX dtype or BFLOAT16"):
        ttnn.where(
            to_device(device, predicate, ttnn.bfloat16), to_device(device, a, dtype), to_device(device, b, ttnn.float32)
        )


def test_addcdiv_mx_refuses_tile_padding(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    a, b, c = _randn(PADDED_SHAPE), _randn(PADDED_SHAPE), _positive(PADDED_SHAPE)
    with expect_error(RuntimeError, "zero tile padding"):
        ttnn.addcdiv(to_device(device, a, dtype), to_device(device, b, dtype), to_device(device, c, dtype), value=0.5)
