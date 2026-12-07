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


# Tensix kernel config window (text + runtime args + CB / semaphore config of one program per core): it spans
# [KERNEL_CONFIG base, L1 unreserved base); tt-metal's default is ~69 KB (70688 B on Blackhole). worker_l1_size at mesh
# open moves the unreserved base: window = L1 size - worker_l1_size - KCFG_BASE. Every extra byte is taken from the
# L1 of EVERY core (CBs and L1 tensors start higher). Measured (tests/time_mk_boundary.py): no launch-gap change
# between 69 / 96 / 141 KB windows.
L1_SIZE = 1536 * 1024
KCFG_BASE = 41888  # Blackhole: L1 allocator base 112576 at the default window of 70688 B
KERNEL_CONFIG_KB = int(os.environ.get("QMK_KERNEL_CONFIG_KB", "200"))  # 0: tt-metal's default; 200: no gap


def worker_l1_size(kernel_config_kb: int) -> int:
    return 0 if not kernel_config_kb else L1_SIZE - (KCFG_BASE + kernel_config_kb * 1024)


def open_mesh(
    topology: str = "torus",
    trace_region_size: int = 0,
    l1_small_size: int = 24576,
    kernel_config_kb: int = KERNEL_CONFIG_KB,
    **kw,
):
    set_mesh_env(topology)
    import ttnn

    ttnn.set_fabric_config(fabric_config(topology))
    kw.setdefault("worker_l1_size", worker_l1_size(kernel_config_kb))
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=l1_small_size, trace_region_size=trace_region_size, **kw
    )
    return mesh


def close_mesh(mesh):
    import ttnn

    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
