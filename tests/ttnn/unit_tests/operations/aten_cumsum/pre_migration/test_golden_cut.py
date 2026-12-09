# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_cumsum: a compact subset of the golden LOOSE_CASES (feature_spec.py), run exactly as
the golden runner does (helpers.make_input at seed 0, x's padding poisoned, helpers.check_cumsum against torch on the
CPU), but through the acceptance suite's ``aten_cumsum_op`` route selection.

The golden INPUTS grid is empty (every golden case is a LOOSE_CASES entry), so the cut takes from LOOSE_CASES:
- every value of every SUPPORTED axis appears in at least one case (``test_cut_covers_every_supported_value``);
- the smallest golden cases, (1, 5) and (8,), and the ones that do the most work per call: the two perf-flagged top-p
  rows (32, 32768) (row split) and (1, 151936) (row-0 compaction), (1, 32, 64, 256) (whole rows per core) and
  (1, 2, 2, 256, 256) (down columns).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import ttnn

from eval.golden_tests.aten_cumsum import helpers as golden
from eval.golden_tests.aten_cumsum.feature_spec import LOOSE_CASES
from ttnn.operations.aten_cumsum import INPUT_TAGGERS, SUPPORTED

# The route selection and the fixture every test calls the operation through live in test_acceptance.py.
_spec = importlib.util.spec_from_file_location(
    "aten_cumsum_pre_migration_acceptance", Path(__file__).with_name("test_acceptance.py")
)
_acceptance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_acceptance)
aten_cumsum_op = _acceptance.aten_cumsum_op

_HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}

# (x shape, dim, op) of each LOOSE_CASES entry in the cut.
CUT = [
    ((32, 32768), -1, "sum"),  # perf: top-p at batch 32, row split; the most elements
    ((1, 151936), -1, "sum"),  # perf: Qwen3's vocabulary, one valid row per tile; the most tiles
    ((1, 32, 64, 256), -1, "sum"),  # whole rows of tiles per core
    ((1, 2, 2, 256, 256), -2, "sum"),  # down columns, tile-aligned
    ((5, 3, 20), 0, "sum"),  # outer dim over partial matrices
    ((4096, 64), -1, "sum"),  # bfloat16 -> bfloat16
    ((8, 1000), -1, "sum"),  # bfloat16 -> float32
    ((2, 25, 34), 1, "sum"),  # bool -> float32, down partial columns
    ((8,), 0, "sum"),  # smallest: int32 -> int32 (dtype=), rank 1
    ((1, 5), -1, "sum"),  # smallest: bool -> int64, one tile
    ((1000,), 0, "prod"),  # float32 cumprod, rank 1
    ((4, 20), -1, "prod"),  # int64 cumprod past int32: wraps
    ((2, 64), -1, "prod"),  # bool cumprod: a running and
]


def _lookup(shape, dim, op):
    found = [c for c in LOOSE_CASES if c["inputs"] == (tuple(shape), dim) and c["op"] == op]
    assert len(found) == 1, f"the cut names golden case {shape} dim {dim} {op}, found {len(found)}"
    return found[0]


def _id(case):
    shape, dim = case["inputs"]
    return "x".join(str(d) for d in shape) + f"_dim{dim}_{case['op']}_{case['dtype']}_{case['out_dtype']}"


CASES = [pytest.param(_lookup(*c), id=_id(_lookup(*c))) for c in CUT]


def _axes(case):
    axes = {k: case[k] for k in ("op", "dtype", "out_dtype", "layout")}
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(case["inputs"], axes)
    return axes


def test_cut_covers_every_supported_value():
    seen = {axis: set() for axis in SUPPORTED}
    for shape, dim, op in CUT:
        for axis, value in _axes(_lookup(shape, dim, op)).items():
            if axis in seen:
                seen[axis].add(value)
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in SUPPORTED.items()}
    assert not any(missing.values()), f"the cut misses SUPPORTED values: {missing}"


@pytest.mark.parametrize("case", CASES)
def test_golden_cut(aten_cumsum_op, device, case):
    # helpers.run_aten_cumsum, step for step, with the call through the route under test.
    shape, dim = case["inputs"]
    extras = case.get("extras", {})
    op, dtype, out_dtype, layout = case["op"], case["dtype"], case["out_dtype"], case["layout"]
    src = extras.get("src", golden.DEFAULT_SRC[dtype])
    dtype_arg = extras.get("dtype_arg", golden.default_dtype_arg(src, out_dtype))
    result = golden.result_dtype(src, dtype_arg)
    assert golden.OUT_CLASS[result] == out_dtype
    x = golden.make_input(shape, dim, op, src, values=extras.get("values"), seed=0)
    expected = golden.pytorch_aten_cumsum(x, dim, op, result)
    holder = golden.HOLDER[src]
    tx = golden.create_ttnn_input_tensor(
        golden.to_holder(x), device, dtype=holder, layout=layout, pad_value=golden.poison(dtype)
    )
    kwargs = {"op": op}
    if src != _HOLDER_NAME[holder]:
        kwargs["src"] = src
    if dtype_arg is not None:
        kwargs["dtype"] = dtype_arg
    out = aten_cumsum_op(tx, dim, **kwargs)
    golden.check_cumsum(out, expected, x=x, dim=dim, op=op, result=result, expected_layout=layout)
