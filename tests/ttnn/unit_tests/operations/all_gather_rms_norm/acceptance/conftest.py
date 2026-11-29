# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the all_gather_rms_norm pre-migration suite.

all_gather_rms_norm is a fabric CCL op: every test needs a mesh opened under FABRIC_2D_TORUS_XY with the production
router payload (14 KiB + 64 B on Blackhole, 7 KiB + 64 B on Wormhole), as the golden suite opens it. The mesh shape a
cluster_axis runs on is the golden suite's own choice (eval/golden_tests/all_gather_rms_norm/topology.registry_mesh):
on a box without wrap links (QuietBox 2 / LoudBox) its snake ring opened as 1 x N (cluster_axis 1) or N x 1
(cluster_axis 0), so Linear and Ring both run on the same N-device group; on a torus system (Galaxy) its system mesh.

`agrn_mesh(topology, cluster_axis)` returns that mesh (cached for the whole session, reopened only when the shape
changes) or skips the test when this cluster cannot run the (topology, cluster_axis) pair. Tests are sorted by
`@pytest.mark.agrn_axis(<cluster_axis>)` (default 1) so each mesh shape opens once.

The op directory's conftest marks every test `use_module_device`; that only affects the root `device` fixture, which
this suite never requests.
"""

from __future__ import annotations

import gc
import os
import sys

import pytest
import ttnn
from loguru import logger

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # --import-mode=importlib: make the suite's helper module (agrn_pm_lib) importable
    sys.path.insert(0, _HERE)

from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.topology import (  # noqa: E402
    FABRIC_CONFIG,
    registry_mesh,
    system_mesh_shape,
)


def pytest_configure(config):
    config.addinivalue_line("markers", "agrn_axis(cluster_axis): the cluster_axis whose mesh the test opens first")


def _axis_of(item):
    marker = item.get_closest_marker("agrn_axis")
    return marker.args[0] if marker is not None else 1


def pytest_collection_modifyitems(items):
    # Group this directory's items by the cluster_axis they open (stable). Other items keep their slots.
    slots = [i for i, item in enumerate(items) if str(item.path).startswith(_HERE)]
    mine = sorted((items[i] for i in slots), key=_axis_of)
    for i, item in zip(slots, mine):
        items[i] = item


def _router_config():
    cfg = ttnn._ttnn.fabric.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = (14 if "blackhole" in ttnn.get_arch_name() else 7) * 1024 + 64
    return cfg


class _MeshCache:
    def __init__(self):
        self.shape = None
        self.mesh = None
        self.fabric_open = False

    def get(self, shape):
        shape = tuple(shape)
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
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*shape), **params)
        self.shape = shape
        logger.info(f"agrn acceptance: opened mesh {shape} (system mesh {system_mesh_shape()})")
        return self.mesh

    def close(self):
        if self.mesh is not None:
            for sub in self.mesh.get_submeshes():
                ttnn.close_mesh_device(sub)
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
            self.shape = None
        if self.fabric_open:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            self.fabric_open = False


@pytest.fixture(autouse=True)
def _release_device_buffers():
    """Free every device buffer a test dropped before the next test plans its L1. A refusal raised after the op
    allocated its output keeps that output alive through the exception traceback's reference cycle until the cycle
    collector runs; on the shared session mesh that leftover L1 buffer would shrink the next test's CB region."""
    yield
    gc.collect()


@pytest.fixture(scope="session")
def _agrn_mesh_cache():
    cache = _MeshCache()
    yield cache
    cache.close()


@pytest.fixture
def agrn_mesh(_agrn_mesh_cache):
    """agrn_mesh(topology, cluster_axis) -> the opened mesh whose cluster_axis group runs `topology`, or skip."""

    def get(topology, cluster_axis):
        shape, why = registry_mesh(topology, cluster_axis)
        if shape is None:
            pytest.skip(f"this cluster cannot run {topology} along cluster_axis {cluster_axis}: {why}")
        return _agrn_mesh_cache.get(shape)

    return get
