# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The one way this model opens the QB2 (tests, benchmarks and the server use the same settings)."""

import ttnn

TRACE_REGION = 200_000_000
MAX_PACKET = 8192  # fabric payload: one stream core's 8 output tiles at 16 rows of bf16


def fabric_router_config():
    c = ttnn._ttnn.fabric.FabricRouterConfig()
    c.max_packet_payload_size_bytes = MAX_PACKET
    return c


FABRIC = {"config": ttnn.FabricConfig.FABRIC_1D_RING, "router_config": fabric_router_config()}
DEVICE = {"l1_small_size": 0, "trace_region_size": TRACE_REGION, "num_command_queues": 1}


def open_mesh(**kw):
    ttnn.set_fabric_config(FABRIC["config"], router_config=FABRIC["router_config"])
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4), **{**DEVICE, **kw})


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    m = open_mesh()
    print("payload", ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes())
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        n = [m.get_fabric_node_id(ttnn.MeshCoordinate(0, i)) for i in (a, b)]
        print("links", a, b, ttnn._ttnn.fabric.get_forwarding_link_indices(m, *n))
    close_mesh(m)
