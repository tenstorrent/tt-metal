# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the indexer_fused pre-migration suite.

indexer_fused is a fused CCL op: it runs on a 2D mesh opened under FABRIC_2D_TORUS_XY (the golden suite's fabric, with
the models' router payload). ``indexer_mesh`` opens the mesh a test asks for through a ``mesh_shape`` parameter (the
system mesh when it names none, or names ``None``), always with a trace region and the program cache enabled, and keeps
it open across tests: it is reopened only when the shape changes. The items of this directory are sorted by mesh shape
(system mesh first) so each shape opens once per session.
"""

from __future__ import annotations

import os

import pytest
import ttnn

from eval.golden_tests.indexer_fused.topology import FABRIC_CONFIG, system_mesh_shape

TRACE_REGION_SIZE = 1 << 25
_HERE = os.path.dirname(os.path.abspath(__file__))


def requested_mesh_shape(node):
    callspec = getattr(node, "callspec", None)
    shape = callspec.params.get("mesh_shape") if callspec is not None else None
    return tuple(shape) if shape else tuple(system_mesh_shape())


def pytest_collection_modifyitems(items):
    slots = [i for i, item in enumerate(items) if str(item.path).startswith(_HERE)]
    system = tuple(system_mesh_shape())

    def key(item):
        shape = requested_mesh_shape(item)
        return (shape != system, shape)

    mine = sorted((items[i] for i in slots), key=key)
    for i, item in zip(slots, mine):
        items[i] = item


def _router_config():
    """The models' fabric router payload: 14 KiB (Blackhole) / 7 KiB (Wormhole) + 64 B of routing info."""
    cfg = ttnn._ttnn.fabric.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = (14 if "blackhole" in ttnn.get_arch_name() else 7) * 1024 + 64
    return cfg


class _MeshCache:
    def __init__(self):
        self.shape = None
        self.mesh = None
        self.fabric_open = False

    def get(self, shape):
        if self.mesh is not None and self.shape == shape:
            return self.mesh
        self.close()
        try:
            from tt_py_test_utils_common.device_params import get_updated_device_params
        except ImportError:
            from tests.scripts.common import get_updated_device_params

        ttnn.set_fabric_config(
            FABRIC_CONFIG,
            ttnn.FabricReliabilityMode.STRICT_INIT,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
            _router_config(),
        )
        self.fabric_open = True
        params = get_updated_device_params({"fabric_config": FABRIC_CONFIG})
        params.pop("fabric_config")
        params["trace_region_size"] = TRACE_REGION_SIZE
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*shape), **params)
        self.shape = shape
        return self.mesh

    def close(self):
        if self.mesh is not None:
            for submesh in self.mesh.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
            self.shape = None
        if self.fabric_open:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            self.fabric_open = False


@pytest.fixture(scope="session")
def _indexer_mesh_cache():
    cache = _MeshCache()
    yield cache
    cache.close()


@pytest.fixture
def indexer_mesh(request, _indexer_mesh_cache):
    """The fabric mesh the test's ``mesh_shape`` parameter names (the system mesh by default), with a trace region
    and the program cache enabled."""
    mesh = _indexer_mesh_cache.get(requested_mesh_shape(request.node))
    mesh.enable_program_cache()
    return mesh
