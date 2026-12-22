# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Device-free: every ttnn call open_mesh_device and close_mesh_device make is replaced by a recorder.

import types

import pytest

import ttnn
from tt_py_test_utils_common.device_params import close_mesh, open_mesh

from ...pipelines.pipeline_api import PipelineAPIMixin, fabric_params

_PRESETS_WH = {
    (1, 4): {"sp": (1, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    (4, 8): {"sp": (8, 1), "tp": (4, 0), "num_links": 4, "topology": ttnn.Topology.Linear},
}
_PRESETS_BH = {
    (1, 4): {"sp": (1, 0), "tp": (4, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    (4, 8): {"sp": (8, 1), "tp": (4, 0), "num_links": 2, "topology": ttnn.Topology.Linear},
}


class _Pipeline(PipelineAPIMixin):
    @classmethod
    def get_pipeline_config(cls, mesh_shape, **overrides):
        presets = _PRESETS_BH if ttnn.device.is_blackhole() else _PRESETS_WH
        return {**presets[tuple(mesh_shape)], **overrides}

    @classmethod
    def get_device_params(cls, mesh_shape, pipeline_config=None):
        if pipeline_config is None:
            pipeline_config = cls.get_pipeline_config(mesh_shape)
        return {"l1_small_size": 32768, **fabric_params(mesh_shape, pipeline_config["topology"])}


class _Mesh:
    def __init__(self, shape, calls):
        self.shape, self.calls, self.submeshes = shape, calls, []

    def create_submesh(self, shape):
        self.calls.append(("create_submesh", _dims(shape)))
        self.submeshes.append(_Mesh(shape, self.calls))
        return self.submeshes[-1]

    def get_submeshes(self):
        return self.submeshes


def _dims(shape):
    return tuple(shape[i] for i in range(shape.dims()))


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def open_mesh_device(mesh_shape, **kwargs):
        calls.append(("open", _dims(mesh_shape), sorted(kwargs)))
        return _Mesh(mesh_shape, calls)

    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: False)
    monkeypatch.setattr(ttnn, "DispatchCoreConfig", lambda *args: args)  # resolving its defaults queries the cluster
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: False)
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda *args: calls.append(("fabric", *args)))
    monkeypatch.setattr(ttnn, "open_mesh_device", open_mesh_device)
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda mesh: calls.append(("close", _dims(mesh.shape))))
    return calls


def _machine(monkeypatch, *, pcie, devices, system):
    monkeypatch.setattr(ttnn, "get_num_pcie_devices", lambda: pcie)
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: devices)
    descriptor = types.SimpleNamespace(shape=lambda: ttnn.MeshShape(*system))
    monkeypatch.setattr(ttnn._ttnn.multi_device, "SystemMeshDescriptor", lambda: descriptor)


OPEN_KWARGS = ["dispatch_core_config", "l1_small_size"]
FABRIC_1D = (
    "fabric",
    ttnn.FabricConfig.FABRIC_1D,
    ttnn.FabricReliabilityMode.STRICT_INIT,
    None,
    ttnn.FabricTensixConfig.DISABLED,
    ttnn.FabricUDMMode.DISABLED,
    ttnn.FabricManagerMode.DEFAULT,
)


def test_galaxy_opens_the_mesh_itself(monkeypatch, calls):
    _machine(monkeypatch, pcie=4, devices=32, system=(8, 4))
    mesh = _Pipeline.open_mesh_device((4, 8))
    assert calls == [FABRIC_1D, ("open", (4, 8), OPEN_KWARGS)]

    _Pipeline.close_mesh_device(mesh)
    assert calls[2:] == [("close", (4, 8)), ("fabric", ttnn.FabricConfig.DISABLED)]
    assert not [name for name in vars(mesh) if name.startswith("opened_")]


def test_all_pcie_opens_a_submesh_of_the_system_mesh(monkeypatch, calls):
    _machine(monkeypatch, pcie=8, devices=8, system=(2, 4))
    mesh = _Pipeline.open_mesh_device((1, 4))
    assert calls == [
        FABRIC_1D,
        ("open", (2, 4), OPEN_KWARGS),
        ("create_submesh", (1, 4)),
    ]

    _Pipeline.close_mesh_device(mesh)
    assert calls[3:] == [("close", (1, 4)), ("close", (2, 4)), ("fabric", ttnn.FabricConfig.DISABLED)]


def test_config_sets_the_fabric(monkeypatch, calls):
    _machine(monkeypatch, pcie=4, devices=32, system=(8, 4))
    _Pipeline.open_mesh_device((4, 8), _Pipeline.get_pipeline_config((4, 8), topology=ttnn.Topology.Ring))
    assert calls[0][:2] == ("fabric", ttnn.FabricConfig.FABRIC_1D_RING)


def test_no_fabric_sets_and_resets_nothing(monkeypatch, calls):
    _machine(monkeypatch, pcie=8, devices=8, system=(2, 4))
    params = _Pipeline.get_device_params((1, 4))
    del params["fabric_config"]  # the root conftest's mesh_device fixture opens fabric-less meshes this way
    close_mesh(open_mesh((1, 4), params))
    assert calls == [("open", (1, 4), OPEN_KWARGS), ("close", (1, 4))]


def test_blackhole_sets_no_router_by_default(monkeypatch, calls):
    _machine(monkeypatch, pcie=4, devices=32, system=(8, 4))
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: True)
    _Pipeline.open_mesh_device((4, 8))
    assert calls[0] == FABRIC_1D


def test_explicit_router_passes_through(monkeypatch, calls):
    _machine(monkeypatch, pcie=4, devices=32, system=(8, 4))
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = 8192
    open_mesh((4, 8), {**_Pipeline.get_device_params((4, 8)), "fabric_router_config": router})
    assert calls[0] == (*FABRIC_1D, router)


def test_failed_open_resets_the_fabric(monkeypatch, calls, expect_error):
    _machine(monkeypatch, pcie=4, devices=32, system=(8, 4))

    def open_mesh_device(mesh_shape, **kwargs):
        calls.append(("open", _dims(mesh_shape)))
        raise RuntimeError("open failed")

    monkeypatch.setattr(ttnn, "open_mesh_device", open_mesh_device)
    with expect_error(RuntimeError, "open failed"):
        _Pipeline.open_mesh_device((4, 8))
    assert calls == [FABRIC_1D, ("open", (4, 8)), ("fabric", ttnn.FabricConfig.DISABLED)]


def test_failed_submesh_closes_the_parent_and_resets_the_fabric(monkeypatch, calls, expect_error):
    _machine(monkeypatch, pcie=8, devices=8, system=(2, 4))

    def create_submesh(self, shape):
        calls.append(("create_submesh", _dims(shape)))
        raise RuntimeError("submesh failed")

    monkeypatch.setattr(_Mesh, "create_submesh", create_submesh)
    with expect_error(RuntimeError, "submesh failed"):
        _Pipeline.open_mesh_device((1, 4))
    assert calls[1:] == [
        ("open", (2, 4), OPEN_KWARGS),
        ("create_submesh", (1, 4)),
        ("close", (2, 4)),
        ("fabric", ttnn.FabricConfig.DISABLED),
    ]


def test_failed_close_still_closes_the_rest_and_resets_the_fabric(monkeypatch, calls, expect_error):
    _machine(monkeypatch, pcie=8, devices=8, system=(2, 4))
    mesh = _Pipeline.open_mesh_device((1, 4))

    def close_mesh_device(mesh):
        calls.append(("close", _dims(mesh.shape)))
        if _dims(mesh.shape) == (1, 4):
            raise RuntimeError("close failed")

    monkeypatch.setattr(ttnn, "close_mesh_device", close_mesh_device)
    with expect_error(RuntimeError, "close failed"):
        _Pipeline.close_mesh_device(mesh)
    assert calls[3:] == [("close", (1, 4)), ("close", (2, 4)), ("fabric", ttnn.FabricConfig.DISABLED)]
