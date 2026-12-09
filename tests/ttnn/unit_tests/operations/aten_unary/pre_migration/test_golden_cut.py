# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The golden coverage cut of aten_unary, through the acceptance suite's ``aten_unary_op`` entry.

Golden cases (eval/golden_tests/aten_unary/feature_spec.py LOOSE_CASES; INPUTS is empty, so its smallest and largest
shapes are those of LOOSE_CASES), checked with the golden suite's own inputs (make_input, its seed 0), upload (x's tile
padding poisoned), reference and tolerances (check_unary): every value of every SUPPORTED axis appears at least once
(op: all 17; dtype: bfloat16, float32, int32; layout: TILE; alignment: tile_aligned, non_aligned), never their
product. Smallest golden shape: (1, 1, 128) (4 tiles); largest: (1, 128, 3072) in elements and (1, 128, 16, 128) in
tiles (512), the most work per call, with the other perf shapes. INVALID cells (int32 with a float-only op) are not
cases here; they are refusals in test_acceptance.py.
"""

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_unary.pre_migration import aten_unary_checks as chk
from tests.ttnn.unit_tests.operations.aten_unary.pre_migration.test_acceptance import aten_unary_op  # noqa: F401

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
_GRID = (2, 3, 64, 512)  # the golden op-coverage grid: 192 tiles, more than the cores, split unevenly


def _cut(shape, op, dtype, **extras):
    name = "x".join(str(d) for d in shape)
    return pytest.param(shape, op, dtype, extras, id=f"{op}-{chk.DTYPE_NAME[dtype]}-{name}")


CUT = [
    _cut((1, 16, 128, 64), "neg", BF16),  # rotate_half's -x2 over q
    _cut((1, 128, 16, 128), "square", F32),  # q_norm's pow(2): non_aligned, the most tiles (512)
    _cut(_GRID, "abs", BF16),
    _cut((64, 4096), "relu", BF16),  # rank 2, wide
    _cut((1, 128, 16, 1), "rsqrt", F32),  # q_norm's rsqrt column: non_aligned, 128 tiles of 16 values
    _cut((64, 4096), "sqrt", BF16),
    _cut((1, 128, 1024), "reciprocal", BF16),
    _cut((1, 16, 128, 128), "exp", F32),  # attention scores in float32
    _cut((1, 16, 128, 128), "log", BF16),
    _cut(_GRID, "sigmoid", BF16),
    _cut((1, 128, 3072), "silu", BF16),  # Qwen3's MLP gate: the most elements
    _cut(_GRID, "tanh", BF16),
    _cut((3, 50, 200), "gelu", BF16),  # partial tiles along both dims, rank 3
    _cut((1, 128, 3072), "gelu_tanh", BF16),
    _cut(_GRID, "gelu_tanh", F32),  # torch's own formula cancels for x < -5 (xtol)
    _cut(_GRID, "erf", BF16),
    _cut((1, 128, 128), "cos", F32, values="rotary"),  # Qwen3's rotary table
    _cut((1, 1, 128), "sin", F32, values="rotary", position=4095),  # the smallest golden shape: a decode angle
    _cut((1, 1, 1024), "square", F32),  # decode RMSNorm: one row in each of 32 tiles
    _cut(_GRID, "neg", I32),
    _cut((1, 128, 1024), "square", I32),  # |x| <= 46340: products past float32's 24 bits stay exact
]


@pytest.mark.parametrize("shape, op, dtype, extras", CUT)
def test_golden_cut(aten_unary_op, device, shape, op, dtype, extras):  # noqa: F811
    x = chk.make_x(shape, op, dtype, **extras)
    x_tt = chk.upload(x, device, dtype)
    out = chk.call(aten_unary_op, x_tt, op=op)
    chk.check(out, x, op=op, dtype=dtype, x_tt=x_tt)
