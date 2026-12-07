# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy fixtures for the pipeline-parallel tests: the 8 x 4 mesh opened once per session with a 2D fabric (the
traced decode's stage-to-stage sockets need it) and a trace region, and its 1 x 4 row submeshes (one pipeline
stage each)."""

from __future__ import annotations

import os

import pytest

import ttnn

MESH_SHAPE = (8, 4)
TRACE_REGION = int(os.environ.get("GLM_PP_TRACE_REGION", 128 << 20))  # bytes per chip, for the traced decode
# an L1_SMALL region per core: the CCLs (all_reduce / all_gather) put their semaphores there instead of in
# interleaved L1, where they stay (held by the program cache / traces) and fragment the top of L1
L1_SMALL = int(os.environ.get("GLM_PP_L1_SMALL", 8192))  # 32 KB: prefill CBs clash with the lower L1 top
# fabric router max packet payload (bytes, 0 = the default): the CCLs move 2 KB bf16 tile pages and ask for 6144
FABRIC_PACKET = int(os.environ.get("GLM_PP_FABRIC_PACKET", 0))


@pytest.fixture(scope="session")
def galaxy():
    if ttnn.get_num_devices() < MESH_SHAPE[0] * MESH_SHAPE[1]:
        pytest.skip(f"needs a {MESH_SHAPE[0]} x {MESH_SHAPE[1]} Galaxy")
    if FABRIC_PACKET:
        rc = ttnn.FabricRouterConfig()
        rc.max_packet_payload_size_bytes = FABRIC_PACKET
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D, router_config=rc)
    else:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), trace_region_size=TRACE_REGION, l1_small_size=L1_SMALL)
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
