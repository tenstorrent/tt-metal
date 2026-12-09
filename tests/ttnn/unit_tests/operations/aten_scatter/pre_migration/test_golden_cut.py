# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_scatter: golden LOOSE_CASES that together carry every value of every SUPPORTED axis.

The golden feature spec has no INPUTS grid (dtype x reduce x include_self alone is 36 cells per shape): all 28 golden
cases are hand-pinned LOOSE_CASES. This cut takes 14 of them, each value combined freely across cases:

- dtype bfloat16 / float32 / int32; layout TILE; mode index_copy / scatter; src_kind tensor / value; dim_kind rows /
  cols / outer (all six mode x dim topologies); alignment tile_aligned / non_aligned; reduce None / sum / prod /
  mean / amax / amin; include_self True / False (test_cut_covers_every_supported_value checks this with the op's own
  INPUT_TAGGERS).
- the smallest golden x (tapas_segment_mean, 64 elements) and the largest ones, which also do the most work per call:
  qwen3_prefill and qwen3_decode (a 1M-element KV cache; decode in two steps, so a program-cache hit must read the new
  index), topp_mask (a permutation scatter over 151936 elements), moe_combine_topk (512 x 1024 sums with every token 8
  times), batch_slot_outer and kt_cache_cols (512K-element x, whole-tile and column topologies).

Each case is built and checked exactly as the golden harness does it (helpers.run_aten_scatter: the same seeds, data
kinds, index patterns, poisoned tile padding, torch reference and tolerances via check_scatter), but the operation is
called through the acceptance suite's route fixture.
"""

from __future__ import annotations

import pytest
import torch

from eval.feature_matrix import apply_input_taggers, invalid_reason
from eval.golden_tests.aten_scatter import helpers as golden
from eval.golden_tests.aten_scatter.feature_spec import CASE_NAMES, INVALID, LOOSE_CASES
from tests.ttnn.unit_tests.operations.aten_scatter.pre_migration import scatter_cases as sc
from tests.ttnn.unit_tests.operations.aten_scatter.pre_migration.test_acceptance import aten_scatter_op  # noqa: F401

pytestmark = pytest.mark.use_module_device

GOLDEN = {CASE_NAMES[case["inputs"]]: case for case in LOOSE_CASES}

CUT = [
    "qwen3_decode",  # bf16 index_copy rows, 2 steps; largest x (with prefill)
    "qwen3_prefill",  # bf16 index_copy rows, 128 whole tile rows
    "kt_cache_cols",  # index_copy cols
    "batch_slot_outer",  # index_copy outer, whole tiles
    "topp_mask",  # scatter cols, a permutation over the vocabulary
    "scatter_outer",  # scatter outer
    "kv_evict_fill",  # index_copy with a number (index_fill_)
    "moe_combine_topk",  # sum, every token 8 times
    "group_prod",  # float32 prod
    "blt_patch_amax",  # amax, include_self False, scatter rows
    "first_occurrence",  # int32 amin
    "tapas_segment_mean",  # float32 mean, include_self False; smallest x
    "one_hot",  # non_aligned scatter with a number
    "outer_partial",  # non_aligned int32 index_copy outer
]


def _axes(case):
    pinned = {k: case[k] for k in ("dtype", "layout", "reduce", "include_self")}
    return {**pinned, **apply_input_taggers(_taggers(), case["inputs"], pinned)}


def _taggers():
    from ttnn.operations.aten_scatter import INPUT_TAGGERS

    return INPUT_TAGGERS


def test_cut_covers_every_supported_value():
    """Every value of every SUPPORTED axis appears in at least one cut case; no cut case is an INVALID cell."""
    from ttnn.operations.aten_scatter import SUPPORTED

    axes = [_axes(GOLDEN[name]) for name in CUT]
    for cell in axes:
        assert invalid_reason(cell, INVALID) is None, f"an INVALID cell in the cut: {cell}"
    missing = {axis: [v for v in values if all(cell[axis] != v for cell in axes)] for axis, values in SUPPORTED.items()}
    missing = {axis: values for axis, values in missing.items() if values}
    assert not missing, f"SUPPORTED values no cut case carries: {missing}"


@pytest.mark.parametrize("name", CUT)
def test_golden_case(aten_scatter_op, device, name):
    """helpers.run_aten_scatter's sequence, through the route fixture."""
    case = GOLDEN[name]
    inputs, dtype = case["inputs"], case["dtype"]
    reduce, include_self = case["reduce"], case["include_self"]
    extras = case.get("extras", {})
    plain = reduce is None
    x, index, src = sc.make_call(inputs, dtype, reduce=reduce, extras=extras, seed=0)
    tx = sc.upload_x(device, dtype, x)
    for step in range(extras.get("steps", 1)):
        if step:  # the next call on the same x: the next positions, new src values
            index = ((index.to(torch.int64) + step) % golden.index_size(inputs)).to(torch.int32)
            if isinstance(src, torch.Tensor):
                kind = extras.get("src", "random" if plain else "normal")
                src = golden.make_values(tuple(src.shape), dtype, kind, seed=2 + 10 * step)
        result = sc.run(
            aten_scatter_op,
            device,
            inputs,
            dtype,
            reduce=reduce,
            include_self=include_self,
            x=x,
            index=index,
            src=src,
            tx=tx,
        )
        x = result.x
