# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused_mesh for test_indexer_fused_bh.py and galaxy/test_indexer_fused_galaxy_4x4_bh.py: the system mesh (or a test's pinned `mesh_shape`) opened under
FABRIC_2D_TORUS_XY (or a test's `fabric_config`) at the models' largest fabric packet payload (or a test's
`fabric_payload`), kept open across tests of the same mesh. Those tests are reordered by mesh shape, fabric and payload
so each opens once. The perf gates keep the
global function-scoped `mesh_device` (a fresh mesh per case).
"""

import os

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import (
    FABRIC_CONFIG,
    system_mesh_shape,
)

TRACE_REGION_SIZE = 1 << 25
L1_SMALL_SIZE = 1 << 15


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "trace_region: open mesh_device with a trace region (the test captures and replays a trace)",
    )
    config.addinivalue_line("markers", "l1_small: open mesh_device with an L1_SMALL region")


def _trace_region_of(item_or_request):
    node = getattr(item_or_request, "node", item_or_request)
    return TRACE_REGION_SIZE if node.get_closest_marker("trace_region") is not None else 0


def _l1_small_of(item_or_request):
    node = getattr(item_or_request, "node", item_or_request)
    return L1_SMALL_SIZE if node.get_closest_marker("l1_small") is not None else 0


def _payload_of(item_or_request):
    """The fabric max packet payload a test opens with: its `fabric_payload` parameter, else the arch maximum."""
    callspec = getattr(getattr(item_or_request, "node", item_or_request), "callspec", None)
    params = callspec.params if callspec is not None else {}
    payload = params.get("fabric_payload")
    return payload if isinstance(payload, int) else max_payload()


def _fabric_of(item_or_request):
    """The fabric a test opens: its `fabric_config` parameter, else FABRIC_CONFIG."""
    callspec = getattr(getattr(item_or_request, "node", item_or_request), "callspec", None)
    params = callspec.params if callspec is not None else {}
    fabric = params.get("fabric_config")
    return fabric if isinstance(fabric, ttnn.FabricConfig) else FABRIC_CONFIG


def _mesh_shape_sort_key(item):
    """Collection-time sort key for grouping tests by mesh shape without querying hardware."""
    callspec = getattr(item, "callspec", None)
    params = callspec.params if callspec is not None else {}
    ms = params.get("mesh_shape")
    if isinstance(ms, tuple):
        return (2, tuple(ms))
    if callable(ms):
        return (1, (ms.__name__,))
    return (0, ())


def _mesh_shape_of(item_or_request):
    """The mesh shape a test opens: the system mesh, unless it pins `mesh_shape` (tuple or setup-time callable)."""
    callspec = getattr(getattr(item_or_request, "node", item_or_request), "callspec", None)
    params = callspec.params if callspec is not None else {}
    ms = params.get("mesh_shape")
    if callable(ms):
        ms = ms()
    if isinstance(ms, tuple):
        return tuple(ms)
    return system_mesh_shape()


_HERE = os.path.dirname(os.path.abspath(__file__))
_SHARED = {
    os.path.join(_HERE, "test_indexer_fused_bh.py"),
    os.path.join(_HERE, "galaxy", "test_indexer_fused_galaxy_4x4_bh.py"),
}


def pytest_collection_modifyitems(items):
    # Group the shared-mesh files' items by mesh shape (stable, so order within a group is kept). Other items keep
    # their positions.
    slots = [i for i, item in enumerate(items) if str(item.path) in _SHARED]
    mine = sorted(
        (items[i] for i in slots),
        key=lambda item: (
            _mesh_shape_sort_key(item),
            str(_fabric_of(item)),
            _payload_of(item),
            _trace_region_of(item),
            _l1_small_of(item),
        ),
    )
    for i, item in zip(slots, mine):
        items[i] = item


def max_payload():
    """The arch maximum the models allow: 14 KiB (Blackhole) / 7 KiB (Wormhole) + 64 B routing info —
    models/demos/deepseek_v3_d_p/tt/moe/init_helpers.py get_max_payload_size()."""
    return (14 if "blackhole" in ttnn.get_arch_name() else 7) * 1024 + 64


def router_config(payload):
    cfg = ttnn._ttnn.fabric.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = payload
    return cfg


class _FabricMeshCache:
    def __init__(self):
        self.mesh_shape = None
        self.trace_region_size = 0
        self.l1_small_size = 0
        self.payload = None
        self.fabric = None
        self.mesh = None

    def get(
        self,
        metal_env_provider,
        mesh_shape=None,
        trace_region_size=0,
        payload=None,
        fabric=FABRIC_CONFIG,
        l1_small_size=0,
    ):
        """`trace_region_size` > 0 reserves a trace region (the trace-replay tests), `l1_small_size` > 0 an L1_SMALL
        region; the other tests open without them."""
        mesh_shape = tuple(mesh_shape or system_mesh_shape())
        payload = payload or max_payload()
        key = (mesh_shape, trace_region_size, payload, fabric, l1_small_size)
        if (
            self.mesh is not None
            and (
                self.mesh_shape,
                self.trace_region_size,
                self.payload,
                self.fabric,
                self.l1_small_size,
            )
            == key
        ):
            return self.mesh
        self.close()
        from tt_py_test_utils_common.device_params import get_updated_device_params
        from tt_py_test_utils_common.metal_env_provider import fabric_request

        env = metal_env_provider.env(
            fabric_request(
                fabric, reliability_mode=ttnn.FabricReliabilityMode.STRICT_INIT, router_config=router_config(payload)
            )
        )
        # get_updated_device_params only reads fabric_config (Blackhole dispatch-axis choice); open_mesh_device
        # must not receive it.
        device_params = get_updated_device_params({"fabric_config": fabric}, env)
        device_params.pop("fabric_config")
        if trace_region_size:
            device_params["trace_region_size"] = trace_region_size
        if l1_small_size:
            device_params["l1_small_size"] = l1_small_size
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*mesh_shape), env=env, **device_params)
        self.mesh_shape, self.trace_region_size, self.payload, self.fabric, self.l1_small_size = key
        return self.mesh

    def close(self):
        if self.mesh is not None:
            for submesh in self.mesh.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
            self.mesh_shape = None
            self.trace_region_size = 0
            self.l1_small_size = 0
            self.payload = None
            self.fabric = None


_CACHE = _FabricMeshCache()


@pytest.fixture
def indexer_fused_mesh(request, metal_env_provider):
    if not ttnn.using_distributed_env():
        num_devices = metal_env_provider.current().get_num_available_devices()
        if num_devices < 2:
            pytest.skip(f"indexer_fused requires at least 2 devices for fabric (found {num_devices})")
    return _CACHE.get(
        metal_env_provider,
        _mesh_shape_of(request),
        trace_region_size=_trace_region_of(request),
        payload=_payload_of(request),
        fabric=_fabric_of(request),
        l1_small_size=_l1_small_of(request),
    )


def pytest_runtest_teardown(item, nextitem):
    # The mesh stays open across the shared-mesh files' tests only: the next tests open their own devices.
    if str(item.path) in _SHARED and (nextitem is None or str(nextitem.path) not in _SHARED):
        _CACHE.close()
