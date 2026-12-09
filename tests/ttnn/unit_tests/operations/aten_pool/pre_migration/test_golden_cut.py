# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for aten_pool: a compact subset of the golden suite's own cases, run every round.

The golden suite (eval/golden_tests/aten_pool) runs once, after the port converges; this cut lets every round catch
what it would. Each case is a LOOSE_CASES entry of its feature spec (INPUTS is empty: every golden case is
hand-pinned), built and checked exactly as the golden suite does (helpers.make_input, x's tile padding poisoned,
helpers.pytorch_aten_pool as the reference, helpers.check_pool's comparison and tolerances), but called through the
acceptance suite's ``aten_pool_op`` fixture, so the same route selection (source / native) applies.

Every value of every axis the op's SUPPORTED lists appears in at least one case (values combined freely, not their
product; test_the_cut_covers_every_supported_value checks it), plus the smallest golden input (golden_k3x2) and the
largest ones, which do the most work per call (vgg16_pool1, c3d_pool, inception_stem_pool), and the golden perf
shapes (resnet50_stem, inception_branch_pool, resnet50_global). The suite runs on one chip (no mesh topology).
"""

import pytest
import ttnn

import tests.ttnn.unit_tests.operations.aten_pool.pre_migration.test_acceptance as _acceptance
from eval.golden_tests.aten_pool.feature_spec import CASES, LOOSE_CASES
from eval.golden_tests.aten_pool.helpers import (
    POISON,
    call_kwargs,
    check_pool,
    create_ttnn_input_tensor,
    make_input,
    pytorch_aten_pool,
)

aten_pool_op = _acceptance.aten_pool_op  # the acceptance suite's route-selecting fixture

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32

# (golden case name, mode, dtype, return_indices): each one a LOOSE_CASES entry. Tags: nd window alignment.
CUT = [
    ("golden_k3x2", "max", BF16, True),  # smallest golden input; 2d inside non_aligned
    ("vgg16_pool1", "max", BF16, False),  # largest golden input (64 x 224 x 224); 2d inside non_aligned
    ("inception_stem_pool", "max", BF16, True),  # overlapping windows, indices; 2d inside non_aligned
    ("vgg_pool_128", "max", BF16, False),  # 2d inside tile_aligned
    ("resnet50_stem", "max", BF16, False),  # perf shape; 2d padded non_aligned
    ("golden_dilated", "max", BF16, True),  # 2d dilated non_aligned (ceil_mode, padding)
    ("resnet50_stem", "max", F32, True),  # float32 with indices; 2d padded non_aligned
    ("label_pool", "max", I32, True),  # int32 labels past 2^24; 2d inside non_aligned
    ("inception_branch_pool", "avg", BF16, False),  # perf shape; 2d padded non_aligned
    ("resnet50_global", "adaptive_avg", BF16, False),  # global pool, perf shape; 2d inside non_aligned
    ("golden_adaptive_max", "adaptive_max", BF16, True),  # 2d ragged non_aligned
    ("c3d_pool", "max", BF16, True),  # one of the largest; 3d inside non_aligned
    ("avg3d_padded", "avg", F32, False),  # 3d padded non_aligned
    ("adaptive_max3d", "adaptive_max", F32, True),  # 3d ragged non_aligned
]


def _loose(name, mode, dtype, return_indices):
    for case in LOOSE_CASES:
        if (
            case["inputs"] == CASES[name]
            and case["mode"] == mode
            and case["dtype"] == dtype
            and case["return_indices"] == return_indices
        ):
            return case
    raise LookupError(f"{name} {mode} {dtype} return_indices={return_indices} is not a golden case")


def _id(entry):
    name, mode, dtype, return_indices = entry
    dt = {BF16: "bf16", F32: "f32", I32: "i32"}[dtype]
    return f"{name}-{mode}-{dt}" + ("-indices" if return_indices else "")


@pytest.mark.parametrize("entry", CUT, ids=[_id(e) for e in CUT])
def test_golden_cut(aten_pool_op, device, entry):
    case = _loose(*entry)
    extras = case.get("extras", {})
    mode, dtype, return_indices = case["mode"], case["dtype"], case["return_indices"]
    x_shape, geometry = case["inputs"]
    cip = extras.get("count_include_pad", True)
    divisor = extras.get("divisor_override")
    x = make_input(x_shape, dtype, values=extras.get("values", "randn"), seed=0)
    expected = pytorch_aten_pool(
        x, mode, geometry, return_indices=return_indices, count_include_pad=cip, divisor_override=divisor
    )
    tx = create_ttnn_input_tensor(x, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=POISON[dtype])
    kwargs = call_kwargs(mode, geometry, return_indices=return_indices, count_include_pad=cip, divisor_override=divisor)
    out = aten_pool_op(tx, **kwargs)
    check_pool(
        out,
        expected,
        x=x,
        mode=mode,
        geometry=geometry,
        return_indices=return_indices,
        count_include_pad=cip,
        divisor_override=divisor,
        expected_layout=ttnn.TILE_LAYOUT,
    )


def test_the_cut_covers_every_supported_value():
    # No device: the cut's cells, tagged by the op's own INPUT_TAGGERS, hold every SUPPORTED value of every axis.
    from ttnn.operations.aten_pool import INPUT_TAGGERS, SUPPORTED

    seen = {axis: set() for axis in SUPPORTED}
    for entry in CUT:
        case = _loose(*entry)
        axes = {k: case[k] for k in ("mode", "return_indices", "dtype", "layout")}
        for name, tagger in INPUT_TAGGERS.items():
            axes[name] = tagger(case["inputs"], axes)
        for axis in SUPPORTED:
            seen[axis].add(axes[axis])
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in SUPPORTED.items()}
    missing = {axis: values for axis, values in missing.items() if values}
    assert not missing, f"SUPPORTED values no cut case exercises: {missing}"
