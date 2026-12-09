# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for aten_compare: golden LOOSE_CASES (feature_spec.py; INPUTS is empty, every golden case is
hand-pinned) chosen so that every value of every axis in the op's SUPPORTED appears at least once (values combined
freely, never their product), plus the smallest and the largest golden calls and the ones that do the most work
(the vocab-wide top-k / top-p warpers, 4748 output tiles; the 384-tile (1, 128, 3072) compare; the causal mask at
prefill). Each case is built and checked with the golden suite's own helpers: its inputs (make_inputs, poisoned tile
padding), its reference (torch on the CPU) and its exact check (bits of torch's bool as bfloat16, zeros in the
output's padding). The call itself goes through the acceptance suite's route-selected ``aten_compare_op``.

Coverage (SUPPORTED axis -> cases):
    op: eq (rowmax, int32 number, mixed int32/f32), ne, lt (top-k, mixed bf16/f32), le (top-p, causal mask), gt,
        ge (batch, outer col/row), logical_and (row, scalar, outer batch/row), logical_or (rank 1, mixed),
        logical_xor (float32)
    dtype: bfloat16, float32, int32; promotion: none, mixed; layout: TILE
    a_bcast: none, batch, row, col, scalar; b_bcast: none, batch, row, col, scalar, number
    output: operand_shape, outer; alignment: tile_aligned, non_aligned
INVALID (an int32 comparison with promotion mixed) is no case.
"""

from __future__ import annotations

import pytest
import ttnn

from eval.golden_tests.aten_compare.feature_spec import LOOSE_CASES
from eval.golden_tests.aten_compare.helpers import (
    check_compare,
    is_number,
    make_inputs,
    padding_fill,
    pytorch_aten_compare,
    upload,
)
from tests.ttnn.unit_tests.operations.aten_compare.pre_migration.test_acceptance import (  # noqa: F401
    aten_compare_op,
)

_VOCAB = 151936


def _loose(a_shape, b_shape, op, dtype, promotion="none"):
    """The one golden LOOSE_CASES entry with these inputs, op, dtype and promotion."""
    found = [
        c
        for c in LOOSE_CASES
        if tuple(c["inputs"][0]) == a_shape
        and (None if c["inputs"][1] is None else tuple(c["inputs"][1])) == b_shape
        and c["op"] == op
        and c["dtype"] == dtype
        and c["promotion"] == promotion
    ]
    assert len(found) == 1, f"golden case {a_shape} {op} {b_shape} {dtype} {promotion}: {len(found)} matches"
    return found[0]


def _id(case):
    a, b = case["inputs"]
    shape = lambda s: "x".join(str(d) for d in s)  # noqa: E731
    return f"{case['op']}-{case['dtype']}-{case['promotion']}-A{shape(a)}_B{'num' if b is None else shape(b)}"


CUT = [
    # the largest same-shape compare (384 tiles), bfloat16, none / none, tile_aligned
    _loose((1, 128, 3072), (1, 128, 3072), "gt", "bfloat16"),
    # the top-k warper: float32, none / scalar, non_aligned, 4748 output tiles (perf shape)
    _loose((1, _VOCAB), (1, 1), "lt", "float32"),
    # the top-p warper: float32, none / number (0.050000000000000044), non_aligned (perf shape)
    _loose((1, _VOCAB), None, "le", "float32"),
    # the causal mask at prefill: int32 (int64 held), row / col, outer (perf shape)
    _loose((1, 1, 1, 1024), (1, 1, 128, 1), "le", "int32"),
    # none / batch: 8 matrices reused over 2
    _loose((2, 8, 64, 128), (1, 8, 64, 128), "ge", "bfloat16"),
    # none / col: x == x.max(-1, keepdim=True)
    _loose((1, 16, 128, 128), (1, 16, 128, 1), "eq", "bfloat16"),
    # none / col, non_aligned (a col ending mid-tile)
    _loose((3, 50, 200), (3, 50, 1), "ne", "bfloat16"),
    # col / row, outer, non_aligned along both dims
    _loose((1, 1, 15, 1), (1, 1, 1, 46), "ge", "bfloat16"),
    # the smallest golden call: rank 1, one element, int32 against a number
    _loose((1,), None, "eq", "int32"),
    # the smallest two-tensor call: rank 1 bool masks, logical_or
    _loose((1,), (1,), "logical_or", "bfloat16"),
    # logical_and: none / row (the causal mask & a key-padding row)
    _loose((1, 1, 128, 1024), (1, 1, 1, 1024), "logical_and", "bfloat16"),
    # logical_and: scalar / none
    _loose((1, 1, 1, 1), (1, 1, 128, 1024), "logical_and", "bfloat16"),
    # logical_and: batch / row, outer (two left-padded prompts)
    _loose((1, 1, 15, 15), (2, 1, 1, 15), "logical_and", "bfloat16"),
    # logical_xor over float32 truth values (+-0, NaN, subnormals, inf)
    _loose((1, 128, 1024), (1, 128, 1024), "logical_xor", "float32"),
    # mixed: bfloat16 widened to float32, none / col
    _loose((1, 128, 1024), (1, 128, 1), "lt", "float32", "mixed"),
    # mixed: int32 past 2^24 rounded to float32
    _loose((1, 128, 1024), (1, 128, 1024), "eq", "float32", "mixed"),
    # mixed: a bool mask or an int64 padding row
    _loose((1, 1, 128, 1024), (1, 1, 1, 1024), "logical_or", "bfloat16", "mixed"),
]


@pytest.mark.parametrize("case", [pytest.param(c, id=_id(c)) for c in CUT])
def test_golden_cut(aten_compare_op, device, case):
    op, dtype, promotion = case["op"], case["dtype"], case["promotion"]
    a, b = make_inputs(case["inputs"], op, dtype, promotion, case.get("extras"), seed=0)
    expected = pytorch_aten_compare(a, b, op)
    pad_a, pad_b = padding_fill(op, a, b)
    ta = upload(a, device, ttnn.TILE_LAYOUT, pad_a)
    tb = b if is_number(b) else upload(b, device, ttnn.TILE_LAYOUT, pad_b)
    out = aten_compare_op(ta, tb, op=op)
    want = 1 if aten_compare_op.mode == "source" else 0
    assert aten_compare_op.last_dispatches == want, "one device program per call"
    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG, f"default output memory_config {out.memory_config()}"
    check_compare(out, expected, a=a, b=b, op=op, expected_layout=ttnn.TILE_LAYOUT)
