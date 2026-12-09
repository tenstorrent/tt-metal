# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""line_schedule bake-off: the op copy in mrs_copy/ with MRS line schedule variants (base = the op's current
schedule), golden-checked then timed by eval/ccl_perf.py (per chip), back to back in one session.
LS_CASES = comma list of LOOSE_CASES indices (default 2,15,6); LS_VARIANTS (default base,alt,alt_own)."""

from eval.golden_tests._ccl import perf_measure  # noqa: F401,I001 — sets the profiler env before any mesh opens

import importlib.util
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
_spec = importlib.util.spec_from_file_location(
    "mrs_line_copy", HERE / "mrs_copy" / "__init__.py", submodule_search_locations=[str(HERE / "mrs_copy")]
)
mrs = importlib.util.module_from_spec(_spec)
sys.modules["mrs_line_copy"] = mrs
_spec.loader.exec_module(mrs)
pd = sys.modules["mrs_line_copy.matmul_reduce_scatter_program_descriptor"]

CASES = os.environ.get("LS_CASES", "2,15,6").split(",")  # "7L": LOOSE_CASES[7] forced to topology=Linear
VARIANTS = os.environ.get("LS_VARIANTS", "base,alt,alt_own").split(",")
EXPS = int(os.environ.get("CCL_PERF_EXPERIMENTS", "5"))
OUT = HERE / "results"


def _params():
    out = []
    for ci in CASES:
        c = LOOSE_CASES[int(ci.rstrip("L"))]
        axes = {k: v for k, v in c.items() if k not in ("inputs", "extras")}
        if ci.endswith("L"):
            axes["topology"] = ttnn.Topology.Linear
        for v in VARIANTS:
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
def test_line_schedule(inputs, axes, extras, variant, perf_mesh, request):
    pd.LINE_SCHED = variant
    call, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=mrs.matmul_reduce_scatter, **axes
    )
    check(call())
    print(f"\n[{request.node.callspec.id}] sim cache keys (G, npo, mode): {sorted(pd._SIM_CACHE)}")
    ccl_perf.run(
        perf_mesh,
        call,
        experiments=EXPS,
        out_path=OUT / f"{request.node.callspec.id}.json",
        label=request.node.callspec.id,
        dispatch=False,
    )


@pytest.mark.parametrize("mesh_shape,fabric_config", [((2, 2), ttnn.FabricConfig.FABRIC_2D)])
@pytest.mark.parametrize("variant", ["base", "alt", "alt_own"])
def test_g2_line(mesh_shape, fabric_config, variant, mesh_device):
    """Correctness only: 2x2 system mesh, TP group of 2 along axis 1 (a G = 2 line)."""
    pd.LINE_SCHED = variant
    c = LOOSE_CASES[15]
    axes = {k: v for k, v in c.items() if k not in ("inputs", "extras")}
    axes["topology"] = ttnn.Topology.Linear
    extras = {k: v for k, v in c["extras"].items() if k not in ("mesh_shape", "fabric_config")}
    call, check = prepare_matmul_reduce_scatter(
        c["inputs"], mesh_device=mesh_device, extras=extras, op=mrs.matmul_reduce_scatter, **axes
    )
    check(call())
