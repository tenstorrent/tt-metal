# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Open the QB2 as the 1x4 mesh (TP=4) with the fabric the fused decode layers use.

The QB2's ethernet graph is a RING 0-1-2-3-0 (2 links per adjacent pair). The default p300_x2 descriptor opens it as a
2x2 mesh; we export our own 1x4 descriptor (tools/qb2_1x4_{ring,line}_mgd.textproto) through TT_MESH_GRAPH_DESC_PATH
BEFORE ttnn creates its context.
  "torus" (default): ring descriptor + FABRIC_2D_TORUS_X (2D routing; the only config that keeps the 3-0 wrap link:
           FABRIC_1D_RING resolves to a plain MESH fabric type off galaxies, tt_metal/fabric/fabric_host_utils.cpp).
           Every chip reaches every other in <= 2 hops.
  "line":  line descriptor + FABRIC_1D over 3 of the 4 links (up to 3 hops).
"""

from __future__ import annotations

import os

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")
MGD = {
    "torus": os.path.join(TOOLS, "qb2_1x4_ring_mgd.textproto"),
    "line": os.path.join(TOOLS, "qb2_1x4_line_mgd.textproto"),
}


def fabric_config(topology: str):
    import ttnn

    return {"torus": ttnn.FabricConfig.FABRIC_2D_TORUS_X, "line": ttnn.FabricConfig.FABRIC_1D}[topology]


def set_mesh_env(topology: str = "torus"):
    """Call before the first ttnn device call (safe to call before `import ttnn`)."""
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = MGD[topology]


def open_mesh(topology: str = "torus", trace_region_size: int = 0, l1_small_size: int = 24576, **kw):
    set_mesh_env(topology)
    import ttnn

    ttnn.set_fabric_config(fabric_config(topology))
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=l1_small_size, trace_region_size=trace_region_size, **kw
    )
    return mesh


def close_mesh(mesh):
    import ttnn

    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
