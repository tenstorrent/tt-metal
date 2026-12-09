# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The golden coverage cut of aten_reduce, run in every round of the port (the golden specs run once, at the end).

The golden suite (``eval/golden_tests/aten_reduce``) has no cartesian INPUTS: its 28 cases are hand-pinned
LOOSE_CASES, and ``test_regression.py`` adds 22 numerics items. The cut takes every LOOSE_CASE (each a model shape,
together the smallest, (1,) int64 amax, and the largest, the (1, 128, 3072) sums and greedy argmax over 151936, and
together every value of every axis SUPPORTED lists; ``test_cut_covers_every_supported_value`` checks that), plus one
or two items of each numerics test: tied extremes across tiles, cores and rows, NaN / +-inf, int32 wraparound and
size-1 dims. Each case is built and checked exactly as the golden suite does it: its own input distributions and
padding poison (``helpers.make_input`` / ``poison``), its reference (``helpers.pytorch_aten_reduce``) and its
comparison and tolerances (``helpers.check_reduce``). The operation is called through the acceptance suite's
route-selected ``aten_reduce_op`` fixture. No golden cell is INVALID or excluded here (EXCLUSIONS is empty), and the
op is single-chip, so no value is left out for want of a mesh.
"""

import pytest
import ttnn

from eval.golden_tests.aten_reduce import helpers as golden
from eval.golden_tests.aten_reduce.feature_spec import LOOSE_CASES
from tests.ttnn.unit_tests.operations.aten_reduce.pre_migration.reduce_cases import (
    Case,
    assert_untouched,
    case_id,
    check,
    upload,
)
from tests.ttnn.unit_tests.operations.aten_reduce.pre_migration.test_acceptance import aten_reduce_op  # noqa: F401

pytestmark = pytest.mark.use_module_device

F32, BF16, I32, BOOL = "float32", "bfloat16", "int32", "bool"


def _from_loose(loose):
    shape, dims = loose["inputs"]
    extras = loose.get("extras", {})
    src = extras.get("src", golden.DEFAULT_SRC[loose["dtype"]])
    return Case(tuple(shape), dims, loose["op"], src, loose["keepdim"], extras.get("values"))


GOLDEN = [_from_loose(loose) for loose in LOOSE_CASES]

# One or two items of each test_regression.py test, as it declares them (shape, dims, op, src, keepdim, values).
NUMERICS = [
    # test_ties: the first of tied extremes, along rows, down 3 tiles of rows, and over a flattened x
    Case((6, 100), (-1,), "argmax", F32, False, "ties"),
    Case((70, 40), (0,), "argmin", F32, True, "ties"),
    Case((2, 40, 50), None, "argmax", F32, False, "ties"),
    # test_nan_propagation (float32): NaN wins, an all -inf row gives index 0, sums propagate NaN
    Case((32, 128), (-1,), "sum", F32, True, "nan"),
    Case((32, 100), (-1,), "max", F32, False, "nan"),
    Case((32, 100), (-1,), "any", F32, False, "nan"),
    # test_int_wraparound: torch's int64 result held in int32, wrapping modulo 2^32
    Case((6, 32, 40), (0,), "sum", "int64", True, "wrap"),
    Case((8, 40), (-1,), "prod", I32, False, "wrap"),
    # test_size_one_dims: max over a size-1 outer dim, all over one True element (the padding is false)
    Case((1, 32, 64), (0,), "max", F32, False, "randn"),
    Case((1,), None, "all", BOOL, False, "ones"),
]


def _params(cases, prefix):
    return [pytest.param(case, id=f"{prefix}-{case_id(case)}-{case.values}") for case in cases]


@pytest.mark.parametrize("case", _params(GOLDEN, "golden") + _params(NUMERICS, "numerics"))
def test_golden_cut(aten_reduce_op, device, case):
    x = case.make_x(0)  # the golden suite's seed
    tx = upload(x, device, case)
    check(aten_reduce_op(tx, case.dims_arg, **case.kwargs()), x, case)
    assert_untouched(tx, x)


def test_cut_covers_every_supported_value():
    # Every value of every SUPPORTED axis appears in at least one case of the cut (values combined freely).
    from ttnn.operations.aten_reduce import INPUT_TAGGERS, SUPPORTED

    seen = {axis: set() for axis in SUPPORTED}
    for case in GOLDEN + NUMERICS:
        axes = {
            "op": case.op,
            "dtype": golden.DTYPE_CLASS[case.src],
            "layout": ttnn.TILE_LAYOUT,
            "keepdim": case.keepdim,
        }
        for axis, tagger in INPUT_TAGGERS.items():
            axes[axis] = tagger((case.shape, case.dims), axes)
        for axis in SUPPORTED:
            seen[axis].add(axes[axis])
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in SUPPORTED.items()}
    assert not any(missing.values()), f"SUPPORTED values no case of the cut reaches: {missing}"
