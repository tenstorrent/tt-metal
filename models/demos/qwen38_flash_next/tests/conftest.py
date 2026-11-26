# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next test setup: default to the Blackhole Galaxy 4x8 torus mesh graph descriptor, and to bf8
routed-expert weights.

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

# Serving takes the bfp4 routed-expert weights by default (QWEN38_MOE_EXPERT_WEIGHTS, tt/run_config.py). The model and
# decoder-layer tests compare against HF at bf8-level tolerances, so they build bf8 experts unless the variable is set;
# the bfp4 formats have their own tests (test_galaxy_moe.py, MoEConfig dtypes set explicitly).
os.environ.setdefault("QWEN38_MOE_EXPERT_WEIGHTS", "bf8")

install_ordered_deallocate()
