# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Profiling driver for indexer_fused (run under scripts/run_safe_pytest.sh --profile): the perf cells (S=640, TP ring of
4 with 2 links: Kimi K3.1 NoPE = PERF FOCUS, GLM-5.3 rope_hadamard, and GLM dims under NoPE as the rope reference)
called a few times after a warm-up, for per-zone device timings."""

import os

import pytest
import ttnn

from eval import ccl_perf

ABLATION = os.environ.get("IF_PERF_ABLATION")
if ABLATION:
    for _k, _v in ccl_perf.PROFILER_ENV.items():  # before the mesh opens
        os.environ.setdefault(_k, _v)

from ttnn.operations.indexer_fused import indexer_fused
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as _pd

# IF_ABLATE=wqb,qr,...: stubbed-payload ablations (indexer_fused_program_descriptor.ABLATE); wrong output by design.
_pd.ABLATE = frozenset(a for a in os.environ.get("IF_ABLATE", "").split(",") if a)
from eval.golden_tests.indexer_fused.helpers import IndexerCase
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import (
    DEEPSEEK,
    FABRIC_PARAMS,
    GLM,
    KIMI,
    _axes,
    _inputs,
)

RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


@pytest.mark.skipif(not RING, reason="no ring stand-in on this cluster")
@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
@pytest.mark.parametrize(
    "model,variant",
    [(KIMI, "nope"), (GLM, "rope_hadamard"), (GLM, "nope")],
    ids=["kimi_nope_focus", "glm_rope_hadamard", "glm_nope"],
)
def test_perf_focus_calls(mesh_device, tp_axis, model, variant):
    case = IndexerCase(
        _inputs(640, model),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=indexer_fused,
        **_axes(1 - tp_axis, ttnn.Topology.Ring, 2, False, variant),
    )
    for _ in range(4):
        case.call()
    ttnn.synchronize_device(mesh_device)


@pytest.mark.skipif(not RING, reason="no ring stand-in on this cluster")
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": 1 << 20}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_perf_focus_synced(mesh_device, tp_axis):
    """Kimi PERF FOCUS as eval/ccl_perf.py runs it (spin op, then traced calls): chips start together, so cross-chip
    zone timings of the exchange are meaningful."""
    case = IndexerCase(
        _inputs(640, KIMI),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=indexer_fused,
        **_axes(1 - tp_axis, ttnn.Topology.Ring, 2, False, "nope"),
    )
    spin = ccl_perf.spin_op(mesh_device)
    spin()
    case.call()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    spin()
    for _ in range(5):
        case.call()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)
    ttnn.synchronize_device(mesh_device)


@pytest.mark.skipif(not RING or not ABLATION, reason="ablation timing only (IF_PERF_ABLATION=<label>)")
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_perf_focus_ablation(mesh_device, tp_axis):
    """The eval/ccl_perf.py protocol on the Kimi PERF FOCUS case (or IF_PERF_MODEL = glm / deepseek, IF_PERF_VARIANT)
    without the golden check, for stubbed-payload ablations of the kernels (wrong output by design) and for timing
    S=640 cells that are not perf cases."""
    model = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[os.environ.get("IF_PERF_MODEL", "kimi")]
    case = IndexerCase(
        _inputs(640, model),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=indexer_fused,
        **_axes(1 - tp_axis, ttnn.Topology.Ring, 2, False, os.environ.get("IF_PERF_VARIANT", "nope")),
    )
    ccl_perf.run(mesh_device, case.call, experiments=5, out_path=None, label=ABLATION)
