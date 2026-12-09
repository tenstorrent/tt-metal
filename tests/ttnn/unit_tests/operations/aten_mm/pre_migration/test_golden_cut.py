# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of ``ttnn.operations.aten_mm:aten_mm`` (part of the pre-migration acceptance suite).

Every value of every axis in the op's SUPPORTED (dtype, layout, transpose_a, transpose_b, alignment, weight_batch,
bias) appears in at least one case, combined freely across cases; every golden INPUTS shape runs (the smallest is the
decode projection, the largest the prefill projection, which does the most work per call), and so do the golden
LOOSE_CASES and the two numerics regressions. Operands, reference and tolerances are the golden suite's own
(``eval/golden_tests/aten_mm/helpers.py``): ``make_operands``, ``pytorch_aten_mm`` (float64 torch.matmul) and
``tolerance_for``, checked with ``check_output``. The golden reference has no bias; with one, the bias row (seeded
separately) is added to it in float64. One device, so no topology axis.

The operation is called through the acceptance suite's ``aten_mm_op`` fixture (source or native route).
"""

import pytest
import torch
import ttnn

from eval.golden_tests.aten_mm.helpers import (
    check_output,
    create_ttnn_input_tensor,
    make_operands,
    pytorch_aten_mm,
    stored,
    tolerance_for,
)
from tests.ttnn.unit_tests.operations.aten_mm.pre_migration.test_acceptance import (  # noqa: F401  (route fixture)
    aten_mm_op,
)

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE = ttnn.TILE_LAYOUT

# The golden feature spec's INPUTS (logical A, B), smallest to largest work per call.
DECODE = ((1, 1024), (1024, 3072))
ATTENTION = ((16, 128, 64), (16, 64, 128))
PREFILL = ((128, 1024), (1024, 3072))

# SUPPORTED as the op declares it (ttnn/ttnn/operations/aten_mm/aten_mm.py), copied so the cut's coverage is checked
# without importing the op's module.
SUPPORTED_VALUES = {
    "dtype": [BF16, F32],
    "layout": [TILE],
    "transpose_a": [False, True],
    "transpose_b": [False, True],
    "alignment": ["tile_aligned", "non_aligned"],
    "weight_batch": ["single", "batched"],
    "bias": [False, True],
}

# (id, inputs, dtype, transpose_a, transpose_b, bias: None | "n" | "1n")
CUT = [
    ("decode_bf16_tb_bias", DECODE, BF16, False, True, "n"),
    ("decode_f32_ta", DECODE, F32, True, False, None),
    ("attention_bf16_batched_ta", ATTENTION, BF16, True, False, None),
    ("attention_f32_batched_tb_bias", ATTENTION, F32, False, True, "1n"),
    ("prefill_bf16", PREFILL, BF16, False, False, None),
    ("prefill_bf16_ta_tb_bias", PREFILL, BF16, True, True, "1n"),
    ("prefill_f32_tb", PREFILL, F32, False, True, None),
    ("prefill_f32_ta_bias", PREFILL, F32, True, False, "n"),
    # the golden LOOSE_CASES
    ("loose_15x1000x50_bf16_tb", ((15, 1000), (1000, 50)), BF16, False, True, None),
    ("loose_wide_n_bf16_tb", ((1, 1024), (1024, 16384)), BF16, False, True, None),
    ("loose_long_k_f32", ((64, 4096), (4096, 64)), F32, False, False, None),
    ("loose_3d_x_bf16_tb", ((2, 15, 1024), (1024, 512)), BF16, False, True, None),
]


def _axes(inputs, dtype, ta, tb, bias):
    (a_shape, b_shape) = inputs
    m, k, n = a_shape[-2], a_shape[-1], b_shape[-1]
    aligned = all(d % 32 == 0 for d in (m, k, n))
    return {
        "dtype": dtype,
        "layout": TILE,
        "transpose_a": ta,
        "transpose_b": tb,
        "alignment": "tile_aligned" if aligned else "non_aligned",
        "weight_batch": "batched" if any(d > 1 for d in b_shape[:-2]) else "single",
        "bias": bias is not None,
    }


def test_cut_covers_every_supported_value():
    seen = {axis: set() for axis in SUPPORTED_VALUES}
    for _, inputs, dtype, ta, tb, bias in CUT:
        for axis, value in _axes(inputs, dtype, ta, tb, bias).items():
            seen[axis].add(value)
    for axis, values in SUPPORTED_VALUES.items():
        missing = [v for v in values if v not in seen[axis]]
        assert not missing, f"the cut never sets {axis} to {missing}"


def _run_golden(device, op, inputs, dtype, ta, tb, bias=None, A=None, B=None, seed=0):
    a_shape, b_shape = inputs
    if A is None:
        A, B = make_operands(a_shape, b_shape, dtype, seed=seed)
    expected = pytorch_aten_mm(A, B)
    kwargs = {"transpose_a": ta, "transpose_b": tb}
    if bias is not None:
        g = torch.Generator().manual_seed(seed + 1)
        n = b_shape[-1]
        row = torch.randn((n,) if bias == "n" else (1, n), generator=g).to(A.dtype)
        expected = expected + row.double().reshape(-1)
        kwargs["bias"] = create_ttnn_input_tensor(row, device, dtype=dtype, layout=TILE)
    ta_dev = create_ttnn_input_tensor(stored(A, ta), device, dtype=dtype, layout=TILE)
    tb_dev = create_ttnn_input_tensor(stored(B, tb), device, dtype=dtype, layout=TILE)
    out = op(ta_dev, tb_dev, **kwargs)
    if op.mode == "source":
        assert op.last_dispatches == 1
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=TILE,
        tolerance=tolerance_for(dtype, expected),
    )
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


@pytest.mark.parametrize(("inputs", "dtype", "ta", "tb", "bias"), [pytest.param(*c[1:], id=c[0]) for c in CUT])
def test_golden_cut(device, aten_mm_op, inputs, dtype, ta, tb, bias):
    _run_golden(device, aten_mm_op, inputs, dtype, ta, tb, bias)


def test_float32_identity_keeps_low_bits(device, aten_mm_op):
    # golden test_regression: A @ I keeps the bits below the matrix unit's 19-bit source registers (1 + k * 2^-20)
    k = torch.arange(64 * 64, dtype=torch.float64).reshape(64, 64) % 1000
    A = (1.0 + k * 2.0**-20).to(torch.float32)
    B = torch.eye(64, dtype=torch.float32)
    _run_golden(device, aten_mm_op, ((64, 64), (64, 64)), F32, False, False, A=A, B=B)


def test_bfloat16_long_k(device, aten_mm_op):
    # golden test_regression: float32 accumulation over K = 4096, compared with float64
    g = torch.Generator().manual_seed(7)
    A = torch.randn(32, 4096, generator=g).to(torch.bfloat16)
    B = torch.randn(4096, 256, generator=g).to(torch.bfloat16)
    _run_golden(device, aten_mm_op, ((32, 4096), (4096, 256)), BF16, False, False, A=A, B=B)
