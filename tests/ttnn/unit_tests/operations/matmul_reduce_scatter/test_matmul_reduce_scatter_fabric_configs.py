# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verifier coverage gaps for matmul_reduce_scatter (added by the verifier; see verification_report.md).

1. Fabric configs the golden suite does not open on a cluster with real wrap links: test_ring_mock.py emits nothing
   there, test_op opens lines under FABRIC_2D and rings under FABRIC_2D_TORUS_X, the perf cases FABRIC_2D_TORUS_XY.
   The port sender's 1D routing branch (hop count instead of destination node) only runs under a 1D config, so the
   op is run here under FABRIC_1D_RING (Ring and Linear) and FABRIC_1D (Linear), and a line under a torus config.
   Ring under FABRIC_1D_RING runs the line schedule: the host cannot connect a worker to the wrap hop under 1D routing
   (setup_fabric_connection raises "Could not find any forwarding direction" for 3 -> 0; first found by this test).
2. Caller errors with num_links=None (the default): a Ring the fabric config cannot carry is a ValueError, never a
   support refusal of a resolved "num_links=0".
"""

from __future__ import annotations

import pytest
import ttnn

from eval.golden_tests._ccl.topology import resolve_pinned_mesh
from ttnn.operations.ccl import Topology

from tests.ttnn.unit_tests.operations.matmul_reduce_scatter.test_matmul_reduce_scatter import (
    CLUSTER_AXIS,
    SHAPES,
    WEIGHT_DTYPE,
    run_and_check,
)

RING_MESH = (1, 4)


def _ring_mesh_available(fabric_config):
    resolved, _ = resolve_pinned_mesh(RING_MESH, Topology.Ring, CLUSTER_AXIS, fabric_config)
    return resolved is not None and tuple(resolved) == RING_MESH


CASES = [
    (ttnn.FabricConfig.FABRIC_1D_RING, Topology.Ring),
    (ttnn.FabricConfig.FABRIC_1D_RING, Topology.Linear),
    (ttnn.FabricConfig.FABRIC_1D, Topology.Linear),
    (ttnn.FabricConfig.FABRIC_2D_TORUS_XY, Topology.Linear),
]


@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config,topology", CASES, ids=lambda v: str(v).split(".")[-1])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_fabric_config(scatter_dim, fabric_config, topology, mesh_shape, mesh_device):
    if not _ring_mesh_available(fabric_config):
        pytest.skip("no 4-chip ring with a wrap link on this cluster")
    a_shape, w_shape = SHAPES["multi_tile"]
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, topology)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
def test_ring_on_non_wrapping_fabric_default_links(topology, cluster_axis, mesh_device, expect_error):
    """Mesh open under plain FABRIC_2D; Ring with num_links=None (the default) is a caller error (ValueError)."""
    import torch

    from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

    rows, cols = tuple(mesh_device.shape)
    g = (rows, cols)[CLUSTER_AXIS]
    if g < 3:
        pytest.skip("a 2-device group has no distinct ring")
    torch.manual_seed(42)
    a = torch.randn((rows, cols, 1, 1, 32 * g, 64)).to(torch.bfloat16)
    w = torch.randn((rows, cols, 64, 32 * g)).to(torch.bfloat16)
    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, r"(?i)ring"):
        matmul_reduce_scatter(tt_a, tt_w, cluster_axis=CLUSTER_AXIS, scatter_dim=-2, topology=Topology.Ring)
