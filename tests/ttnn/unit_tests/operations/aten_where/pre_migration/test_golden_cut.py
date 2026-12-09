# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_where, run every migration round (the golden suite itself runs once, at the end).

The golden feature spec has no cartesian INPUTS (eval/golden_tests/aten_where/feature_spec.py: dtype x cond_dtype is
12 cells per shape); its 27 cases are hand-pinned LOOSE_CASES. The cut takes 17 of them:
- every value of every axis the op's SUPPORTED lists appears in at least one case (test_cut_covers_supported checks
  it with the op's own INPUT_TAGGERS);
- the largest golden cases, which do the most work per call: the batch-of-two masked heads (2, 16, 128, 128) (512
  tiles), the large where (1, 128, 3072) in float32 and bfloat16 (384 tiles), the prefill masked_fill of the scores
  (1, 16, 128, 128) in float32 and bfloat16 (256 tiles, the bank-affine split) and the rank-4 grid (2, 3, 64, 512)
  (192 tiles, split unevenly);
- the smallest golden case: the decode eager mask (1, 1, 1, 46) (one partial tile).
Each case is built, run and checked exactly as the golden suite does it (helpers.make_inputs: poisoned tile padding,
special values; helpers.pytorch_aten_where: the reference; helpers.check_exact: every element's bits, the output's
holder / layout / shape and zeros in its tile padding), but through the suite's ``aten_where_op`` fixture (route
selection, from this directory's conftest.py).
"""

from __future__ import annotations

import pytest
import ttnn

from eval.feature_matrix import apply_input_taggers
from eval.golden_tests.aten_where.feature_spec import LOOSE_CASES
from eval.golden_tests.aten_where.helpers import (
    COND_HOLDER,
    COND_POISON,
    HOLDER,
    POISON,
    check_exact,
    create_ttnn_input_tensor,
    is_number,
    make_inputs,
    pytorch_aten_where,
    to_holder,
)

X = (1, 16, 128, 128)
M = (1, 1, 128, 128)
GRID = (2, 3, 64, 512)
BIG = (1, 128, 3072)

# (inputs, dtype, cond_dtype) of the LOOSE_CASES in the cut; cond / a / b broadcast tags in the comments.
CUT = [
    ((BIG, BIG, BIG), "float32", "bfloat16"),  # none / none / none: the large where, a perf shape
    ((BIG, BIG, BIG), "bfloat16", "bfloat16"),  # the large where in bfloat16, a perf shape
    ((GRID, GRID, GRID), "float32", "bfloat16"),  # rank 4, 192 tiles, uneven split
    (((2, 1, 128, 128), (2, 16, 128, 128), (2, 16, 128, 128)), "float32", "bfloat16"),  # batch / none / none: largest
    (((2, 1, 1, 128), (2, 1, 128, 128), (2, 8, 128, 128)), "float32", "bfloat16"),  # row / batch / none
    (((1, 16, 128, 1), X, X), "float32", "bfloat16"),  # col / none / none: _safe_softmax
    (((128, 128), (1, 1), (1, 1)), "float32", "bfloat16"),  # none / scalar / scalar: SDPA's tril, 0.0 / -inf
    (((2, 8, 64, 128), (2, 8, 64, 1), (128,)), "float32", "bfloat16"),  # none / col / row
    (((1,), (1024,), (1, 128, 1024)), "float32", "bfloat16"),  # scalar / row / none
    ((M, None, X), "float32", "bfloat16"),  # batch / number / none: masked_fill of the scores, a perf shape
    ((M, None, X), "bfloat16", "bfloat16"),  # the same in bfloat16, a perf shape
    ((GRID, GRID, (1, 3, 64, 512)), "int32", "bfloat16"),  # none / none / batch: full-range int32
    (((1, 1, 1, 128), None, M), "bool", "bfloat16"),  # row / number / none: causal.masked_fill(pad, False)
    (
        ((1, 1, 1, 46), (1, 1, 1, 1), None),
        "bfloat16",
        "bfloat16",
    ),  # none / scalar / number: decode eager mask, smallest
    (((3, 50, 200), (3, 50, 200), (3, 50, 1)), "bfloat16", "bfloat16"),  # none / none / col, non_aligned
    (((1, 128, 1024), (1, 128, 1024), (1, 128, 1024)), "float32", "float32"),  # a float32 cond holding any values
    ((M, X, None), "bfloat16", "int32"),  # batch / none / number: a uint8 mask held in int32 over bfloat16 scores
]


def _golden(key):
    inputs, dtype, cond_dtype = key
    found = [
        c
        for c in LOOSE_CASES
        if tuple(c["inputs"]) == inputs and c["dtype"] == dtype and c.get("cond_dtype", "bfloat16") == cond_dtype
    ]
    assert len(found) == 1, f"the cut's case {key} must be exactly one golden LOOSE_CASE, found {len(found)}"
    return found[0]


def _shape_id(inputs):
    def one(shape):
        return "num" if shape is None else "x".join(str(d) for d in shape)

    cond, a, b = inputs
    return f"C{one(cond)}_A{one(a)}_B{one(b)}"


def _params():
    return [pytest.param(_golden(key), id=f"{key[1]}-{key[2]}_cond-{_shape_id(key[0])}") for key in CUT]


def test_cut_covers_supported():
    """Every value of every SUPPORTED axis appears in at least one case of the cut (tags from the op's taggers)."""
    from ttnn.operations.aten_where import INPUT_TAGGERS, SUPPORTED  # type: ignore

    seen = {axis: set() for axis in SUPPORTED}
    for key in CUT:
        case = _golden(key)
        axes = {"dtype": case["dtype"], "cond_dtype": case["cond_dtype"], "layout": case["layout"]}
        axes.update(apply_input_taggers(INPUT_TAGGERS, case["inputs"], axes))
        for axis in SUPPORTED:
            seen[axis].add(axes[axis])
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in SUPPORTED.items()}
    assert not any(missing.values()), f"SUPPORTED values the cut misses: {missing}"


@pytest.mark.parametrize("case", _params())
def test_golden_cut(device, aten_where_op, case):
    inputs, dtype, cond_dtype, layout = case["inputs"], case["dtype"], case["cond_dtype"], case["layout"]
    cond, a, b = make_inputs(inputs, dtype, cond_dtype, case.get("extras"), seed=0)
    expected = to_holder(pytorch_aten_where(cond, a, b, dtype))
    holder = HOLDER[dtype]
    cond_holder = COND_HOLDER[cond_dtype]
    tc = create_ttnn_input_tensor(cond, device, dtype=cond_holder, layout=layout, pad_value=COND_POISON[cond_holder])
    ta, tb = (
        (
            v
            if is_number(v)
            else create_ttnn_input_tensor(to_holder(v), device, dtype=holder, layout=layout, pad_value=POISON[holder])
        )
        for v in (a, b)
    )
    kwargs = {"dtype": dtype} if (is_number(a) and is_number(b)) or dtype == "bool" else {}
    out = aten_where_op(tc, ta, tb, **kwargs)
    assert aten_where_op.last_dispatches == (1 if aten_where_op.mode == "source" else 0)
    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    check_exact(out, expected, cond=cond, a=a, b=b, dtype=dtype, expected_layout=layout)
