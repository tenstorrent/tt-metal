# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_binary, through the acceptance suite's route selection.

The golden suite (eval/golden_tests/aten_binary: TARGET x INPUTS, LOOSE_CASES and the numerics tests) runs once,
after the port converges. This cut runs every round:

- both golden INPUTS: the smallest, (1,15,1024)x(1,15,1024) (broadcast none, non_aligned), and the largest,
  (2,8,64,128)x(1,8,64,1) (broadcast col, tile_aligned, the most work per call), each under several op x dtype cells;
- every LOOSE_CASE (row bias, Python-number scale, int32 counter, one-element tensor, alpha, small unaligned div);
- the three numerics regression tests (bf16 ties, fp32 inf / nan, int32 wraparound).

Together they cover every value of every SUPPORTED axis: op add / sub / mul / div, dtype bfloat16 / float32 / int32,
layout TILE, broadcast none / row / col / scalar, alignment tile_aligned / non_aligned. INVALID (int32 div) is not a
case. Each case uses the golden suite's own inputs (helpers.make_inputs, seed 0), reference
(helpers.pytorch_aten_binary) and tolerances (helpers.TOLERANCES / DIV_TOLERANCES through eval.metrics.check_output).
The operation is called only through the ``aten_binary_op`` fixture of ``test_acceptance.py``.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.aten_binary.helpers import (
    DIV_TOLERANCES,
    TOLERANCES,
    create_ttnn_input_tensor,
    make_inputs,
    pytorch_aten_binary,
)
from eval.metrics import check_output

_spec = importlib.util.spec_from_file_location(
    "aten_binary_pre_migration_acceptance", Path(__file__).with_name("test_acceptance.py")
)
_acceptance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_acceptance)

# The acceptance suite's route selection (source | native, TT_PRE_MIGRATION_*), shared rather than duplicated.
aten_binary_op = _acceptance.aten_binary_op

BF16, FP32, INT32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
SMALLEST = ((1, 15, 1024), (1, 15, 1024))
LARGEST = ((2, 8, 64, 128), (1, 8, 64, 1))


def _run(entry, device, inputs, op, dtype, extras=None, a=None, b=None):
    """helpers.run_aten_binary, with the call made through ``entry`` and the output placement checked too."""
    extras = extras or {}
    alpha = extras.get("alpha", 1)
    a_shape, b_shape = inputs
    if a is None:
        a, b = make_inputs(a_shape, b_shape, dtype, op, scalar=extras.get("scalar"), seed=0)
    expected = pytorch_aten_binary(a, b, op, alpha)
    ta = create_ttnn_input_tensor(a, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tb = (
        b
        if not isinstance(b, torch.Tensor)
        else create_ttnn_input_tensor(b, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    )
    kwargs = {"op": op}
    if alpha != 1:
        kwargs["alpha"] = alpha
    out = entry(ta, tb, **kwargs)
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM
    tol = (DIV_TOLERANCES if op == "div" else TOLERANCES).get(dtype, TOLERANCES[dtype])
    return check_output(
        out, expected, shape=list(expected.shape), dtype=dtype, expected_layout=ttnn.TILE_LAYOUT, tolerance=tol
    )


# (inputs, op, dtype, extras); ids follow the golden suite's shape ids.
CUT = [
    # golden INPUTS[0], the smallest: broadcast none, non_aligned
    pytest.param(SMALLEST, "add", BF16, {}, id="A1x15x1024_B1x15x1024-add-bf16"),
    pytest.param(SMALLEST, "div", BF16, {}, id="A1x15x1024_B1x15x1024-div-bf16"),
    pytest.param(SMALLEST, "sub", INT32, {}, id="A1x15x1024_B1x15x1024-sub-int32"),
    pytest.param(SMALLEST, "mul", FP32, {}, id="A1x15x1024_B1x15x1024-mul-fp32"),
    # golden INPUTS[1], the largest: broadcast col, tile_aligned
    pytest.param(LARGEST, "mul", BF16, {}, id="A2x8x64x128_B1x8x64x1-mul-bf16"),
    pytest.param(LARGEST, "sub", BF16, {}, id="A2x8x64x128_B1x8x64x1-sub-bf16"),
    pytest.param(LARGEST, "div", FP32, {}, id="A2x8x64x128_B1x8x64x1-div-fp32"),
    pytest.param(LARGEST, "add", FP32, {}, id="A2x8x64x128_B1x8x64x1-add-fp32"),
    pytest.param(LARGEST, "mul", INT32, {}, id="A2x8x64x128_B1x8x64x1-mul-int32"),
    pytest.param(LARGEST, "add", INT32, {}, id="A2x8x64x128_B1x8x64x1-add-int32"),
    # LOOSE_CASES
    pytest.param(((1, 32, 1024), (1024,)), "add", BF16, {}, id="loose-A1x32x1024_B1024-add-bf16-row"),
    pytest.param(
        ((4, 64, 64), None), "mul", BF16, {"scalar": 0.08838834764831845}, id="loose-A4x64x64_Bscalar-mul-bf16"
    ),
    pytest.param(((1, 32), None), "add", INT32, {"scalar": 1}, id="loose-A1x32_Bscalar-add-int32"),
    pytest.param(((1, 1, 1, 128), (1,)), "sub", FP32, {}, id="loose-A1x1x1x128_B1-sub-fp32-one-element"),
    pytest.param(SMALLEST, "add", BF16, {"alpha": 2}, id="loose-A1x15x1024_B1x15x1024-add-bf16-alpha2"),
    pytest.param(((1, 7, 33), (1, 7, 33)), "div", FP32, {}, id="loose-A1x7x33_B1x7x33-div-fp32"),
]


@pytest.mark.parametrize(("inputs", "op", "dtype", "extras"), CUT)
def test_golden_cut(aten_binary_op, device, inputs, op, dtype, extras):
    _run(aten_binary_op, device, inputs, op, dtype, extras)


def test_bfloat16_round_half_to_even(aten_binary_op, device):
    # test_regression.py: 1 + k * 2^-8 lies halfway between bfloat16 neighbours for odd k; torch rounds to even.
    k = torch.arange(1, 1 + 32 * 64, dtype=torch.float32).reshape(1, 32, 64) % 7
    a = torch.ones(1, 32, 64, dtype=torch.bfloat16)
    b = (k * 2.0**-8).to(torch.bfloat16)
    _run(aten_binary_op, device, ((1, 32, 64), (1, 32, 64)), "add", BF16, a=a, b=b)


def test_float32_inf_nan(aten_binary_op, device):
    # test_regression.py: inf and nan propagate as in IEEE arithmetic.
    inf, nan = float("inf"), float("nan")
    a = torch.tensor([[1.0, inf, -inf, nan, 0.0, -2.0] * 6], dtype=torch.float32)
    b = torch.tensor([[inf, inf, 1.0, 2.0, 0.0, 0.0] * 6], dtype=torch.float32)
    for op in ("add", "sub", "mul"):
        expected = pytorch_aten_binary(a, b, op)
        ta = ttnn.from_torch(a.clone(), dtype=FP32, layout=ttnn.TILE_LAYOUT, device=device)
        tb = ttnn.from_torch(b.clone(), dtype=FP32, layout=ttnn.TILE_LAYOUT, device=device)
        got = ttnn.to_torch(aten_binary_op(ta, tb, op=op))
        assert torch.equal(torch.isnan(got), torch.isnan(expected)), f"{op}: nan pattern differs"
        finite = ~torch.isnan(expected)
        assert torch.equal(got[finite], expected[finite]), f"{op}: {got[finite]} != {expected[finite]}"


def test_int32_wraparound(aten_binary_op, device):
    # test_regression.py: two's-complement wraparound, as torch on the CPU.
    a = torch.tensor([[2**31 - 1, -(2**31), 46341, -7] * 8], dtype=torch.int32)
    b = torch.tensor([[1, -1, 46341, 3] * 8], dtype=torch.int32)
    for op in ("add", "sub", "mul"):
        _run(aten_binary_op, device, ((1, 32), (1, 32)), op, INT32, a=a, b=b)
