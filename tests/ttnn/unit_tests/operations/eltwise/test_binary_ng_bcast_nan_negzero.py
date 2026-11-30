# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# A bf16 pack turns a NaN output into inf and -0.0 into +0.0, so each case uses an op whose output
# shows the input's NaN or sign of zero as a finite value or +-inf.

import math

import pytest
import torch
import ttnn

NAN = float("nan")

# Enough tiles that each core walks several broadcast repeats.
FULL = (4, 8, 96, 64)
ROW = (4, 8, 1, 64)
COL = (4, 8, 96, 1)
SCALAR = (1, 1, 1, 1)


def _pattern(shape, values):
    vals = torch.tensor(values, dtype=torch.float32)
    idx = torch.arange(math.prod(shape)) % len(vals)
    return vals[idx].reshape(shape).to(torch.bfloat16)


def _assert_match(out, golden):
    out, golden = out.double(), golden.double()
    ok = (torch.isnan(out) & torch.isnan(golden)) | ((out == golden) & (torch.signbit(out) == torch.signbit(golden)))
    assert ok.all(), f"{(~ok).sum().item()}/{out.numel()} mismatches"


def _golden(torch_op, *operands):
    return torch_op(*torch.broadcast_tensors(*(t.double() for t in operands))).to(torch.bfloat16)


def _to_device(t, device):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _run(device, ttnn_op, torch_op, a, b):
    out = ttnn.to_torch(ttnn_op(_to_device(a, device), _to_device(b, device)))
    _assert_match(out, _golden(torch_op, a, b))


# (broadcast operand shape, other operand shape); row_col broadcasts the row operand in the LLK.
SHAPES = {"row": (ROW, FULL), "col": (COL, FULL), "scalar": (SCALAR, FULL), "row_col": (ROW, COL)}

ISCLOSE = (lambda a, b: ttnn.isclose(a, b, equal_nan=True), lambda a, b: torch.isclose(a, b, equal_nan=True))

# 1 / -0 = -inf; isclose(NaN, NaN, equal_nan) is True only if the NaN survives.
CASES = {
    ("div", "b"): (ttnn.div, torch.div, [-0.0, 0.0, 1.0, -0.0], [1.0]),
    ("isclose", "a"): (*ISCLOSE, [NAN, 1.0, NAN, -2.0], [NAN]),
    ("isclose", "b"): (*ISCLOSE, [NAN, 1.0, NAN, -2.0], [NAN]),
}


@pytest.mark.parametrize("kind", list(SHAPES))
@pytest.mark.parametrize("op, side", list(CASES))
def test_bcast_keeps_nan_negzero(device, op, side, kind):
    ttnn_op, torch_op, bcast_vals, other_vals = CASES[(op, side)]
    bcast_shape, other_shape = SHAPES[kind]
    bcast, other = _pattern(bcast_shape, bcast_vals), _pattern(other_shape, other_vals)
    a, b = (bcast, other) if side == "a" else (other, bcast)
    _run(device, ttnn_op, torch_op, a, b)


@pytest.mark.parametrize("abs_side", ["a", "b"])
def test_col_bcast_with_pre_activation(device, abs_side):
    # ABS on the broadcast operand moves the op to the reader broadcast; ABS on the other keeps the LLK broadcast.
    a = _pattern(FULL, [-1.0, 3.0, -6.0, 0.25])
    b = _pattern(COL, [-0.0, 2.0, -4.0, 0.0])
    act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS)]
    out = ttnn.div(
        _to_device(a, device),
        _to_device(b, device),
        input_tensor_a_activations=act if abs_side == "a" else [],
        input_tensor_b_activations=act if abs_side == "b" else [],
    )
    golden = _golden(torch.div, a.abs() if abs_side == "a" else a, b.abs() if abs_side == "b" else b)
    _assert_match(ttnn.to_torch(out), golden)


def test_snake_beta_row_bcast(device):
    # x + sin^2(alpha*x)/beta is -inf for beta = -0.0.
    x = torch.ones((1, 1, 32, 32), dtype=torch.bfloat16)
    alpha = torch.ones((1, 1, 1, 32), dtype=torch.bfloat16)
    beta = _pattern((1, 1, 1, 32), [-0.0, 0.0])
    golden = _golden(lambda x_, a_, b_: x_ + torch.sin(a_ * x_) ** 2 / b_, x, alpha, beta)
    out = ttnn.snake_beta(_to_device(x, device), _to_device(alpha, device), _to_device(beta, device))
    _assert_match(ttnn.to_torch(out), golden)


# These ops mishandle -0.0 and subnormals, so the broadcast flushes them to +0.0, as before this fix.
FLUSHED = {
    "where": (lambda c, x: ttnn.where(c, x, ttnn.neg(x)), lambda c, x: torch.where(c != 0, x, -x), [1.0, 2.0]),
    "pow": (lambda b, x: ttnn.pow(x, b), lambda b, x: torch.pow(x, b), [0.0, 1.0]),
    "xlogy": (lambda b, x: ttnn.xlogy(x, b), lambda b, x: torch.xlogy(x, b), [1.0, 2.0]),
    "atan2": (lambda b, x: ttnn.atan2(x, b), lambda b, x: torch.atan2(x, b), [0.0]),
}


@pytest.mark.parametrize("op", list(FLUSHED))
def test_bcast_flushes_negzero_for_some_ops(device, op):
    ttnn_op, torch_op, x_vals = FLUSHED[op]
    bcast = _pattern(ROW, [-0.0, 1e-39, -1e-39, 0.0])
    x = _pattern(FULL, x_vals)
    out = ttnn.to_torch(ttnn_op(_to_device(bcast, device), _to_device(x, device)))
    flushed = torch.where(bcast.abs() < 2.0**-126, torch.zeros_like(bcast), bcast)
    _assert_match(out, _golden(torch_op, flushed, x))
