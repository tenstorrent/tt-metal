# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""w_prefetch bake-off: op_base (unmodified copy of the op) vs op_cand (matmul reader does the W path before the A
path so the next piece's W read + multicast overlaps the current piece's matmul). op_cand variants:
  w = W first always; s = W first only when A is resident and W streams; s3 = s + W_DEPTH 3. Each case is golden-checked, then timed by the eval/ccl_perf.py protocol (fastest / slowest chip).

  MRS_VARIANTS  comma list (default "base,s"); MRS_CASES comma list of LOOSE_CASES indices, a trailing "L" forces
  Topology.Linear (default "14"); CCL_PERF_EXPERIMENTS (default 5); MRS_CHECK_ONLY=1 skips timing.
Results: results/<case>_<variant>.json (python -m eval.ccl_perf compare base.json split.json).
"""

from eval.golden_tests._ccl import perf_measure  # noqa: F401,I001 — profiler env before any mesh opens

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests._ccl.mesh_fixtures import fabric_config_of
from eval.golden_tests._ccl.topology import resolve_pinned_mesh, system_mesh_shape
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

HERE = Path(__file__).parent
EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", "5"))
VARIANTS = os.environ.get("MRS_VARIANTS", "base,s").split(",")
CASES = os.environ.get("MRS_CASES", "14").split(",")
CHECK_ONLY = os.environ.get("MRS_CHECK_ONLY") == "1"


_SPEC = {"base": ("base", None, 2), "w": ("cand", "w", 2), "s": ("cand", "streamed", 2), "s3": ("cand", "streamed", 3)}


def _load(variant):
    name = f"mrs_wp_{variant}"
    if name in sys.modules:
        return sys.modules[name].matmul_reduce_scatter
    pkg, mode, depth = _SPEC[variant]
    d = HERE / f"op_{pkg}"
    spec = importlib.util.spec_from_file_location(name, d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    desc = sys.modules[f"{name}.matmul_reduce_scatter_program_descriptor"]
    desc.W_DEPTH = depth
    if mode is not None:
        desc.ORDER_MODE = mode
    return mod.matmul_reduce_scatter


def _case(key):
    c = LOOSE_CASES[int(key.rstrip("L"))]
    axes = {k: v for k, v in c.items() if k not in ("inputs", "extras")}
    if key.endswith("L"):
        axes["topology"] = ttnn.Topology.Linear
    return c["inputs"], axes, c["extras"]


PARAMS = []
for key in CASES:
    inputs, axes, extras = _case(key)
    # alternate variant order per case (A B, then B A) against slot bias
    order = VARIANTS if len(PARAMS) // max(1, len(VARIANTS)) % 2 == 0 else VARIANTS[::-1]
    for v in order:
        PARAMS.append(pytest.param(inputs, axes, extras, v, key, id=f"c{key}-{v}"))


@pytest.fixture(name="perf_mesh")
def perf_mesh(request, _fabric_mesh_cache):
    extras, axes = request.node.callspec.params["extras"], request.node.callspec.params["axes"]
    shape = system_mesh_shape()
    if extras.get("mesh_shape"):
        resolved, _ = resolve_pinned_mesh(
            extras["mesh_shape"], axes["topology"], axes["cluster_axis"], extras.get("fabric_config")
        )
        shape = resolved or shape
    return _fabric_mesh_cache.get(
        fabric_config_of(request, fabric_config_for), shape, trace_region_size=ccl_perf.TRACE_REGION_SIZE
    )


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("inputs,axes,extras,variant,key", PARAMS)
def test_variant(inputs, axes, extras, variant, key, perf_mesh):
    op = _load(variant)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=perf_mesh, extras=extras, op=op, **axes)
    check(call())
    if CHECK_ONLY:
        return
    ccl_perf.run(
        perf_mesh,
        call,
        experiments=EXPERIMENTS,
        out_path=HERE / "results" / f"c{key}_{variant}.json",
        label=f"c{key}-{variant}",
        meta={"case": key, "variant": variant},
        dispatch=False,
    )
