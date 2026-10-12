# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next test setup: default to the Blackhole Galaxy 4x8 torus mesh graph descriptor.

Under TT_METAL_SIMULATOR every ttnn.deallocate synchronizes its device first (sim.install_ordered_deallocate).
Hardware runs are untouched.
"""
import os
from pathlib import Path

from models.demos.qwen38_flash_next.sim import install_ordered_deallocate

# The Milestone-0 Galaxy is a 4x8 2D torus; the fabric needs this descriptor before the mesh opens.
os.environ.setdefault(
    "TT_MESH_GRAPH_DESC_PATH",
    str(
        Path(__file__).resolve().parents[4]
        / "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto"
    ),
)

install_ordered_deallocate()
