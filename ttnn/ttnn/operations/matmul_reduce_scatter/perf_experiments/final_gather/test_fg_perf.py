# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""final_gather A/B: base_op (the op's current kernels) vs cand_op (final own-tile gather: coalesced runs, two batches
in flight; cand_b8 = same with 8-packet batches), golden-checked,
then timed by eval/ccl_perf.py (per chip), back to back in one session; variant order alternates per case.
FG_CASES = comma list of LOOSE_CASES indices ("2L": force Linear); CCL_PERF_EXPERIMENTS (default 5)."""

from eval.golden_tests._ccl import perf_measure  # noqa: F401,I001 — sets the profiler env before any mesh opens

import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests._ccl.mesh_fixtures import fabric_config_of
from eval.golden_tests._ccl.topology import resolve_pinned_mesh
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import wt_ops  # noqa: E402

VARIANTS = os.environ.get("FG_VARIANTS", "base_op,cand_op,cand_b8").split(",")

CASES = os.environ.get("FG_CASES", "0,16,11,2,7").split(",")
EXPS = int(os.environ.get("CCL_PERF_EXPERIMENTS", "5"))
OUT = HERE / "results"


def _params():
    out = []
    for n, ci in enumerate(CASES):
        c = LOOSE_CASES[int(ci.rstrip("LR"))]
        axes = {k: v for k, v in c.items() if k not in ("inputs", "extras")}
        if ci.endswith("L"):
            axes["topology"] = ttnn.Topology.Linear
        if ci.endswith("R"):
            axes["topology"] = ttnn.Topology.Ring
        order = VARIANTS if n % 2 == 0 else VARIANTS[::-1]
        for v in order:
            out.append(pytest.param(c["inputs"], axes, c["extras"], v, id=f"c{ci}-{v}"))
    return out


@pytest.fixture(name="perf_mesh")
def perf_mesh(request, _fabric_mesh_cache):
    extras, axes = request.node.callspec.params["extras"], request.node.callspec.params["axes"]
    resolved, _ = resolve_pinned_mesh(
        extras["mesh_shape"], axes["topology"], axes["cluster_axis"], extras.get("fabric_config")
    )
    return _fabric_mesh_cache.get(
        fabric_config_of(request, fabric_config_for), resolved, trace_region_size=ccl_perf.TRACE_REGION_SIZE
    )


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("inputs,axes,extras,variant", _params())
def test_fg_perf(inputs, axes, extras, variant, perf_mesh, request):
    mod = wt_ops.load(
        "cand_op" if variant.startswith("cand") else ("zone_op" if variant.startswith("zone") else variant)
    )
    if variant.startswith("zone"):
        mod.matmul_reduce_scatter_program_descriptor.FG_NOWRITE = variant == "zone_nowrite"
    if variant.startswith("cand"):
        mod.matmul_reduce_scatter_program_descriptor.FINAL_BATCH = 8 if variant == "cand_b8" else 4
    op = mod.matmul_reduce_scatter
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=perf_mesh, extras=extras, op=op, **axes)
    out = call()
    if variant != "zone_nowrite":
        check(out)
    print(f"\nFG_CHECK {request.node.callspec.id} PASS", flush=True)
    ccl_perf.run(
        perf_mesh,
        call,
        experiments=EXPS,
        out_path=OUT / f"{request.node.callspec.id}.json",
        label=request.node.callspec.id,
        dispatch=False,
    )
