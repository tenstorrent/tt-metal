# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_sort: a compact subset of the golden LOOSE_CASES (feature_spec.py), each run as the
golden suite runs it (its input distribution, x's held torch dtype, poisoned tile padding, torch's reference and
helpers.check_sort, which is exact: an ordering op has no precision to lose), but called through the suite's
``aten_sort_op`` fixture so the native run guards it like every acceptance case.

The golden INPUTS grid is empty (every golden case is a hand-pinned LOOSE_CASES entry), so "smallest and largest"
are taken over LOOSE_CASES: ``sort_rank1`` (100 elements) and the vocabulary rows ``hf_topp`` / ``hf_topk``
(1 x 151936: 4748 tiles, the most work per call) with the other long lines (``gpt2_sort_desc``, ``llama_topk_50``,
``expert_argsort_long``) and the most elements (``attn_topk_32``, 262144). Every SUPPORTED value of every axis is in
at least one case (test_cut_covers_every_supported_value checks it without a device).
"""

import pytest

import aten_sort_pm_helpers as H
from eval.golden_tests.aten_sort import helpers as golden  # type: ignore
from eval.golden_tests.aten_sort.feature_spec import CASES, LOOSE_CASES, TARGET  # type: ignore

aten_sort_op = H.load_acceptance().aten_sort_op  # the driver's route selection and native guard

CUT = [
    "sort_rank1",  # smallest: rank 1, float32 ascending, non_aligned
    "hf_topp",  # largest sort: long, HF's top-p input (151916 tied -inf)
    "hf_topk",  # largest topk: long_line_topk
    "gpt2_sort_desc",  # bfloat16, long, non_aligned, descending
    "llama_topk_50",  # bfloat16 long topk, 4 lines in one tile row
    "expert_argsort_long",  # int32 (int64 ids) long sort
    "attn_topk_32",  # bfloat16 topk, the most elements
    "moe_routing_1024",  # topk_select, the MoE perf target
    "deepseek_routing",  # sorted=False
    "mask_sort",  # bool held in bfloat16, descending, at a positive dim
    "sort_down_50",  # second_last, int32, non_aligned
    "head_topk_tokens",  # second_last topk
    "channel_sort",  # outer, bfloat16 descending
    "outer_topk_2",  # outer topk, the smallest, partial tiles
]

_BY_INPUTS = {case["inputs"]: case for case in LOOSE_CASES}


def _golden(name):
    return _BY_INPUTS[CASES[name]]


def _tags(inputs):
    """dim_kind, alignment and row_length as feature_spec.py defines them (the op's INPUT_TAGGERS)."""
    mode, shape, dim, k = inputs
    d = dim % len(shape)
    n = shape[d]
    kind = "last" if d == len(shape) - 1 else "second_last" if d == len(shape) - 2 else "outer"
    aligned = kind == "outer" or n % 32 == 0
    tiles = n if kind == "outer" else -(-n // 32)
    return {
        "mode": mode,
        "dim_kind": kind,
        "alignment": "tile_aligned" if aligned else "non_aligned",
        "row_length": "long" if tiles > 64 else "short",
    }


def test_cut_covers_every_supported_value():
    seen = {axis: set() for axis in TARGET}
    for name in CUT:
        case = _golden(name)
        axes = {"dtype": case["dtype"], "layout": case["layout"], "order": case["order"], **_tags(case["inputs"])}
        for axis, value in axes.items():
            seen[axis].add(value)
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in TARGET.items()}
    assert not any(missing.values()), f"the cut misses SUPPORTED values: {missing}"


@pytest.mark.parametrize("name", CUT)
def test_golden_cut(device, aten_sort_op, name):
    case = _golden(name)
    inputs, dtype, order = case["inputs"], case["dtype"], case["order"]
    extras = case.get("extras", {})
    mode, shape, dim, k = inputs
    src = extras.get("src", golden.DEFAULT_SRC[dtype])
    sorted_ = extras.get("sorted", True)
    x = golden.make_input(shape, golden.norm_dim(dim, len(shape)), src, extras.get("values", "logits"), seed=0)
    expected = golden.pytorch_aten_sort(x, inputs, order)
    held = golden.to_holder(x)
    x_dev = golden.create_ttnn_input_tensor(
        held, device, dtype=dtype, layout=case["layout"], pad_value=golden.poison(order, dtype)
    )
    outs = aten_sort_op(x_dev, **golden.call_kwargs(inputs, order, sorted_))
    golden.check_sort(
        outs,
        expected,
        x=held,
        inputs=inputs,
        order=order,
        sorted_=sorted_,
        dtype=dtype,
        expected_layout=case["layout"],
    )
    assert aten_sort_op.last_dispatches == H.expected_dispatches(aten_sort_op)
    H.assert_input_unchanged(x_dev, held)
