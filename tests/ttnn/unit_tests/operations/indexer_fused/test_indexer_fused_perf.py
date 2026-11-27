# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Profiling driver for indexer_fused (run under scripts/run_safe_pytest.sh --profile): the perf cells (S=640, TP ring of
4 with 2 links: Kimi K3.1 NoPE = PERF FOCUS, GLM-5.3 rope_hadamard, and GLM dims under NoPE as the rope reference)
called a few times after a warm-up, for per-zone device timings."""

import pytest
import ttnn

from ttnn.operations.indexer_fused import indexer_fused
from eval.golden_tests.indexer_fused.helpers import IndexerCase
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import FABRIC_PARAMS, GLM, KIMI, _axes, _inputs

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
