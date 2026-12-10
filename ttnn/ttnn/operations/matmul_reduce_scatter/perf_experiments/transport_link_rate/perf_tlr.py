# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""eval/ccl_perf protocol on the transport_link_rate COPY of matmul_reduce_scatter (mrs/).

Variant knobs (env, read by mrs/matmul_reduce_scatter_program_descriptor.py): see the TT_TLR_* block there.
Usage: as eval/golden_tests/matmul_reduce_scatter/perf_measure.py with CCL_PERF_NODEIDS, plus --import-mode=prepend.
test_once: one golden-checked call + MRS_ONCE_CALLS timed calls (for the zone profile).
"""

import json
import os
from pathlib import Path

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
import importlib, os as _os

matmul_reduce_scatter = importlib.import_module(
    "ttnn.operations.matmul_reduce_scatter.perf_experiments.transport_link_rate." + _os.environ.get("TLR_PKG", "mrs")
).matmul_reduce_scatter
from eval.golden_tests._ccl import mesh_fixtures
from eval import ccl_perf

import pytest

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

perf_mesh, test_perf_measure = perf_measure.build(
    "matmul_reduce_scatter_tlr",
    op=matmul_reduce_scatter,
    prepare=prepare_matmul_reduce_scatter,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)


def _once_params():
    params = ccl_perf.golden_params({"test_op": _parametrize_cases(), "test_op_loose": _loose_cases()})
    wanted = json.loads(Path(os.environ["CCL_PERF_NODEIDS"]).read_text())
    return [pytest.param(*v, id=f"golden{i:05d}") for i, (_, v) in enumerate(ccl_perf.select_nodeids(params, wanted))]


@pytest.mark.parametrize("inputs,axes,extras", _once_params() if os.environ.get("CCL_PERF_NODEIDS") else [])
def test_once(inputs, axes, extras, perf_mesh):
    import ttnn

    call, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=matmul_reduce_scatter, **axes
    )
    if not os.environ.get("TT_MRS_ABLATE"):
        check(call())
    for _ in range(int(os.environ.get("MRS_ONCE_CALLS", "1"))):
        out = call()
    ttnn.synchronize_device(perf_mesh)
    ttnn.ReadDeviceProfiler(perf_mesh)
