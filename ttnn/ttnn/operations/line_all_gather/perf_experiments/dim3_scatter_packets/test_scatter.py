# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dim3_scatter_packets bake-off: the op (base) vs lag_scatter/ (cand: multi-row scatter packets), same session,
eval/ccl_perf.py protocol, exact golden check before every timing.

    LAG_SET=main|domain CCL_PERF_EXPERIMENTS=5 CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile \\
        ttnn/ttnn/operations/line_all_gather/perf_experiments/dim3_scatter_packets/test_scatter.py -s
Results: <dir>/<case>__<variant>.json; compare with python -m eval.ccl_perf compare.
"""
from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
import copy
import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests.line_all_gather.helpers import prepare_line_all_gather
from eval.golden_tests.line_all_gather.test_golden import _loose_cases
from eval.golden_tests.line_all_gather.topology import fabric_config_of, mesh_shape_of
from ttnn.operations.line_all_gather import line_all_gather as base_op  # type: ignore

from .lag_scatter import line_all_gather as cand_op  # noqa: E402

OPS = {"base": base_op, "cand": cand_op}
OUT = Path(os.environ.get("CCL_PERF_OUT", ".eval/ccl_perf_scatter"))
CASES = _loose_cases()


def _variant(idx, shape=None, dtype=None):
    inputs, axes, extras = copy.deepcopy(list(CASES[idx].values))
    name = CASES[idx].id
    if shape is not None:
        inputs = (tuple(shape),)
        axes["dtype"] = dtype
        name = f"d{axes['dim']}_{'x'.join(map(str, shape))}_{str(dtype).split('.')[-1]}"
    return name, inputs, axes, extras


def _params():
    if os.environ.get("LAG_SET", "main") == "recheck":
        sel = [
            (_variant(4), ("cand", "base")),
            (_variant(5, (1, 1, 1792, 1408), ttnn.bfloat16), ("base", "cand")),
            (_variant(5, (1, 1, 1792, 704), ttnn.bfloat8_b), ("cand", "base")),
            (_variant(5), ("base", "cand")),
        ]
    elif os.environ.get("LAG_SET", "main") == "main":
        sel = [(_variant(5), ("base", "cand")), (_variant(4), ("cand", "base"))]
    else:
        sel = [
            (_variant(4), ("base", "cand")),  # focus, order reversed vs the main set
            (_variant(5), ("cand", "base")),
            (_variant(5, (1, 1, 1792, 704), ttnn.bfloat8_b), ("base", "cand")),  # Wt 22: 4 runs a packet
            (_variant(5, (1, 1, 256, 1024), ttnn.bfloat8_b), ("cand", "base")),  # Wt 32: 3 runs a packet
            (_variant(5, (1, 1, 1792, 704), ttnn.bfloat16), ("base", "cand")),  # bf16 Wt 22: 2 runs a packet
            (_variant(5, (1, 1, 1792, 1408), ttnn.bfloat16), ("cand", "base")),  # bf16 Wt 44: 1 run (same walk)
        ]
    out = []
    for (name, inputs, axes, extras), order in sel:
        for v in order:
            out.append(pytest.param(inputs, axes, extras, v, id=f"{name}__{v}"))
    return out


@pytest.fixture(name="perf_mesh")
def perf_mesh(request, _fabric_mesh_cache):
    return _fabric_mesh_cache.get(
        fabric_config_of(request), mesh_shape_of(request), trace_region_size=ccl_perf.TRACE_REGION_SIZE
    )


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("inputs,axes,extras,variant", _params())
def test_scatter(inputs, axes, extras, variant, perf_mesh, request):
    case = request.node.callspec.id
    call, check = prepare_line_all_gather(inputs, mesh_device=perf_mesh, extras=extras, op=OPS[variant], **axes)
    check(call())
    ccl_perf.run(
        perf_mesh,
        call,
        experiments=perf_measure.EXPERIMENTS,
        out_path=OUT / f"{case}.json",
        label=case,
        meta={"op": f"line_all_gather_{variant}", "case": case, "experiments": perf_measure.EXPERIMENTS},
    )
