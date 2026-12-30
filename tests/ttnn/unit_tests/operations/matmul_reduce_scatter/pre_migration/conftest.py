# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Mesh fixtures of the matmul_reduce_scatter pre-migration suite.

matmul_reduce_scatter is a multi-device op: the group lies along mesh axis 1. Two meshes, each opened with a trace
region (the trace replay tests need one) and the production fabric router config the golden suite opens with
(eval/golden_tests/_ccl/mesh_fixtures.py production_router_config: 7 KiB + 64 B packets on Wormhole):

- ``mrs_line_mesh``: the system mesh under FABRIC_2D (no wrap): every Linear case.
- ``mrs_ring_mesh``: all chips opened as one 1 x N row under FABRIC_2D_TORUS_X, the golden suite's ring stand-in
  (eval/golden_tests/_ccl/topology.py ring_mock_meshes: an R x C box with an even side closes a snake ring): every
  Ring case.

The opened mesh is cached for the session and only reopened when the fabric config or shape changes; the Ring tests
come last in each file so a run opens each mesh once.
"""

from __future__ import annotations

import pytest
import ttnn

TRACE_REGION_SIZE = 1 << 25


def system_mesh_shape():
    shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
    return tuple(shape[i] for i in range(shape.dims()))


def _production_router_config():
    cfg = ttnn._ttnn.fabric.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = (14 if "blackhole" in ttnn.get_arch_name() else 7) * 1024 + 64
    return cfg


class _MeshCache:
    def __init__(self):
        self.key = None
        self.mesh = None
        self.fabric_on = False

    def get(self, fabric_config, mesh_shape):
        key = (fabric_config, tuple(mesh_shape))
        if self.mesh is not None and self.key == key:
            return self.mesh
        self.close()
        try:
            from tt_py_test_utils_common.device_params import get_updated_device_params
        except ImportError:
            from tests.scripts.common import get_updated_device_params

        ttnn.set_fabric_config(
            fabric_config,
            ttnn.FabricReliabilityMode.STRICT_INIT,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
            _production_router_config(),
        )
        self.fabric_on = True
        params = get_updated_device_params({"fabric_config": fabric_config})
        params.pop("fabric_config", None)
        params["trace_region_size"] = TRACE_REGION_SIZE
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*mesh_shape), **params)
        self.key = key
        return self.mesh

    def close(self):
        if self.mesh is not None:
            for submesh in self.mesh.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
            self.key = None
        if self.fabric_on:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            self.fabric_on = False


@pytest.fixture(scope="session")
def _mrs_mesh_cache():
    cache = _MeshCache()
    yield cache
    cache.close()


@pytest.fixture
def mrs_line_mesh(_mrs_mesh_cache):
    """The system mesh, FABRIC_2D: Linear along axis 1 (G = the system mesh's column count)."""
    return _mrs_mesh_cache.get(ttnn.FabricConfig.FABRIC_2D, system_mesh_shape())


@pytest.fixture
def mrs_ring_mesh(_mrs_mesh_cache):
    """Every chip as one 1 x N row under FABRIC_2D_TORUS_X: a ring along axis 1 (G = N)."""
    rows, cols = system_mesh_shape()
    return _mrs_mesh_cache.get(ttnn.FabricConfig.FABRIC_2D_TORUS_X, (1, rows * cols))
