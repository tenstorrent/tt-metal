# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy fixtures for the pipeline-parallel tests: the 8 x 4 mesh opened once per session with a 2D fabric (the
traced decode's stage-to-stage sockets need it) and a trace region, and its 1 x 4 row submeshes (one pipeline
stage each).

Under ``tt-run`` every rank opens its own mesh (its host's Galaxy, or its part of one): ``GLM53_MESH_SHAPE`` (e.g.
``8x2``) sets its shape when it is not the whole 8 x 4."""

from __future__ import annotations

import os

import pytest

import ttnn

MESH_SHAPE = tuple(int(v) for v in os.environ.get("GLM53_MESH_SHAPE", "8x4").lower().split("x"))
# Tensor L1 per core. Below the default (~1.39 MB) the kernel-config buffer grows: qkv_decode's kernels (63 KB) and
# flash_mqa_decode's (33 KB) do not fit the default 69 KB together, so the second loaded only once the first was done
# (~9 us per attention). 0: the default.
WORKER_L1 = int(os.environ.get("GLM53_WORKER_L1", 1345000))
# GLM53_FABRIC=ring closes the 8-long mesh axis (the TP8 columns) into a ring: at most 4 hops instead of 7.
FABRIC = {"line": ttnn.FabricConfig.FABRIC_2D, "ring": ttnn.FabricConfig.FABRIC_2D_TORUS_Y}[
    os.environ.get("GLM53_FABRIC", "line")
]
TRACE_REGION = int(os.environ.get("GLM_PP_TRACE_REGION", 128 << 20))  # bytes per chip, for the traced decode


def open_galaxy():
    extra = {"worker_l1_size": WORKER_L1} if WORKER_L1 else {}
    return ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), trace_region_size=TRACE_REGION, **extra)


@pytest.fixture(scope="session")
def galaxy():
    if ttnn.get_num_devices() < MESH_SHAPE[0] * MESH_SHAPE[1]:
        pytest.skip(f"needs a {MESH_SHAPE[0]} x {MESH_SHAPE[1]} Galaxy")
    ttnn.set_fabric_config(FABRIC)
    mesh = open_galaxy()
    yield mesh
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(scope="session")
def stages(galaxy):
    return [
        galaxy.create_submesh(ttnn.MeshShape(1, MESH_SHAPE[1]), ttnn.MeshCoordinate(r, 0)) for r in range(MESH_SHAPE[0])
    ]


@pytest.fixture(scope="session")
def stage(stages):
    return stages[0]


@pytest.fixture(scope="session")
def column(galaxy):
    """An 8 x 1 column submesh: one TP8 stage (TP along mesh axis 0)."""
    return galaxy.create_submesh(ttnn.MeshShape(MESH_SHAPE[0], 1), ttnn.MeshCoordinate(0, 0))


@pytest.fixture(params=["tp4", "tp8"])
def tp_stage(request):
    """A TP4 row stage or a TP8 column stage."""
    return request.getfixturevalue("stage" if request.param == "tp4" else "column")


@pytest.fixture(scope="session")
def column_stages(galaxy):
    """The Galaxy's 4 columns as 8 x 1 submeshes: TP8 pipeline stages."""
    return [
        galaxy.create_submesh(ttnn.MeshShape(MESH_SHAPE[0], 1), ttnn.MeshCoordinate(0, c)) for c in range(MESH_SHAPE[1])
    ]
