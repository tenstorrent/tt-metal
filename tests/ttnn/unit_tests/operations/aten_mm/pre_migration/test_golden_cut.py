# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The golden coverage cut of aten_mm: what the golden suite would catch, in a few calls per round.

Every value of every SUPPORTED axis appears in at least one case (combined freely, never their product):
dtype {bfloat16, float32}, layout {TILE}, transpose_a / transpose_b {False, True}, alignment {tile_aligned,
non_aligned}, weight_batch {single, batched}, bias {False, True}. The cases run on the golden INPUTS (all three:
the decode projection is the smallest, the prefill projection the largest), the golden LOOSE_CASES as declared, and
the two numerics regressions. INVALID and EXCLUSIONS are empty.

Each call goes through the acceptance suite's route (``aten_mm_op``) and is checked with the golden suite's own
operands, reference (``pytorch_aten_mm``) and tolerances (``tolerance_for``).
"""

from __future__ import annotations

import pytest
import torch
import ttnn
from eval.golden_tests.aten_mm.feature_spec import LOOSE_CASES
from eval.golden_tests.aten_mm.helpers import (
    create_ttnn_input_tensor,
    make_bias,
    make_operands,
    pytorch_aten_mm,
    stored,
    tolerance_for,
)

from tests.ttnn.unit_tests.operations.aten_mm.pre_migration import test_acceptance as acceptance

aten_mm_op = acceptance.aten_mm_op  # the acceptance suite's route selection: every call below goes through it
assert_one_dispatch, check_against = acceptance.assert_one_dispatch, acceptance.check_against

BF16, FP32 = ttnn.bfloat16, ttnn.float32

# The golden INPUTS (logical A, B): Qwen3-0.6B's decode projection (M = 1: non_aligned), its prefill projection
# (tile_aligned) and 16-head attention (batched B).
DECODE = ((1, 1024), (1024, 3072))
PREFILL = ((128, 1024), (1024, 3072))
ATTENTION = ((16, 128, 64), (16, 64, 128))


def run_golden(op, device, inputs, *, dtype, transpose_a, transpose_b, bias, A=None, B=None, seed=0):
    """The golden suite's run_aten_mm, calling the operation through the suite's route."""
    a_shape, b_shape = inputs
    if A is None:
        A, B = make_operands(a_shape, b_shape, dtype, seed=seed)
    bias_values = make_bias(b_shape[-1], dtype, seed=seed) if bias else None
    expected = pytorch_aten_mm(A, B, bias_values)
    a = create_ttnn_input_tensor(stored(A, transpose_a), device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    b = create_ttnn_input_tensor(stored(B, transpose_b), device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    kwargs = {}
    if bias_values is not None:
        kwargs["bias"] = create_ttnn_input_tensor(bias_values, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    out = op(a, b, transpose_a=transpose_a, transpose_b=transpose_b, **kwargs)
    assert_one_dispatch(op)
    check_against(out, expected, dtype, tolerance_for(dtype, expected))


def _id(inputs, dtype, ta, tb, bias):
    a, b = ("x".join(str(d) for d in shape) for shape in inputs)
    dt = "bf16" if dtype == BF16 else "fp32"
    return f"A{a}_B{b}-{dt}-ta{int(ta)}-tb{int(tb)}-bias{int(bias)}"


# (inputs, dtype, transpose_a, transpose_b, bias)
CUT = [
    (PREFILL, BF16, False, True, True),
    (PREFILL, FP32, True, False, False),
    (DECODE, BF16, False, True, False),
    (DECODE, BF16, False, False, True),
    (DECODE, FP32, True, True, True),
    (ATTENTION, BF16, False, True, False),
    (ATTENTION, BF16, True, True, True),
    (ATTENTION, FP32, True, False, True),
]


@pytest.mark.parametrize("inputs, dtype, transpose_a, transpose_b, bias", [pytest.param(*c, id=_id(*c)) for c in CUT])
def test_golden_inputs(device, aten_mm_op, inputs, dtype, transpose_a, transpose_b, bias):
    run_golden(aten_mm_op, device, inputs, dtype=dtype, transpose_a=transpose_a, transpose_b=transpose_b, bias=bias)


@pytest.mark.parametrize(
    "loose",
    [
        pytest.param(c, id=_id(c["inputs"], c["dtype"], c["transpose_a"], c["transpose_b"], c["bias"]))
        for c in LOOSE_CASES
    ],
)
def test_golden_loose_cases(device, aten_mm_op, loose):
    assert loose["layout"] == ttnn.TILE_LAYOUT
    run_golden(
        aten_mm_op,
        device,
        loose["inputs"],
        dtype=loose["dtype"],
        transpose_a=loose["transpose_a"],
        transpose_b=loose["transpose_b"],
        bias=loose["bias"],
    )


def test_float32_identity_keeps_low_bits(device, aten_mm_op):
    # The golden numerics regression: float32 stays float32 (bits below the matrix unit's 19-bit sources survive).
    k = torch.arange(64 * 64, dtype=torch.float64).reshape(64, 64) % 1000
    A = (1.0 + k * 2.0**-20).to(torch.float32)
    B = torch.eye(64, dtype=torch.float32)
    run_golden(
        aten_mm_op, device, ((64, 64), (64, 64)), dtype=FP32, transpose_a=False, transpose_b=False, bias=False, A=A, B=B
    )


def test_bfloat16_long_k(device, aten_mm_op):
    # The golden numerics regression: bfloat16 over K = 4096 accumulates in float32.
    g = torch.Generator().manual_seed(7)
    A = torch.randn(32, 4096, generator=g).to(torch.bfloat16)
    B = torch.randn(4096, 256, generator=g).to(torch.bfloat16)
    run_golden(
        aten_mm_op,
        device,
        ((32, 4096), (4096, 256)),
        dtype=BF16,
        transpose_a=False,
        transpose_b=False,
        bias=False,
        A=A,
        B=B,
    )
