# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The kernel-config ring growth for ``gdn_core`` without a device: the worker_l1_size it asks for, and the production
mesh open (``open_partition_b_mesh``) passing it in a form ttnn's ``open_mesh_device`` and its binding accept."""

import inspect
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_core


class _Opened(Exception):
    pass


@pytest.mark.skipif(TP_SIZE != 4, reason="gdn_core runs at TP=4")
def test_worker_l1_size_follows_the_switch():
    off = {"QWEN38_FUSED_OFF": "gdn_core"}
    assert gdn_core.worker_l1_size({}) == 1_460_288 - 48 * 1024  # gdn_core is a default
    assert gdn_core.worker_l1_size(off) is None
    assert gdn_core.worker_l1_size({"QWEN38_FUSED": "gdn_core"}) == 1_460_288 - 48 * 1024
    assert gdn_core.worker_l1_size({**off, gdn_core.RING_ENV: "1"}) is None
    assert gdn_core.worker_l1_size({"QWEN38_FUSED": "gdn_core", gdn_core.RING_ENV: "0"}) is None
    ring = {"QWEN38_FUSED": "gdn_core", gdn_core.RING_ENV: "1"}
    assert gdn_core.worker_l1_size(ring) == 1_460_288 - 48 * 1024
    assert gdn_core.worker_l1_size({"QWEN38_FUSED": "gdn_core", gdn_core.WORKER_L1_ENV: "1329216"}) == 1_329_216
    assert gdn_core.worker_l1_size({"QWEN38_FUSED": "gdn_core", gdn_core.WORKER_L1_ENV: "0"}) is None


def test_binding_takes_worker_l1_size():
    # the binding's worker_l1_size is a size_t: a negative value fails as "incompatible function arguments"
    assert "worker_l1_size: int" in ttnn._ttnn.multi_device.open_mesh_device.__doc__
    assert "worker_l1_size" in inspect.signature(ttnn.open_mesh_device).parameters


@pytest.mark.skipif(TP_SIZE != 4, reason="hard-coded 1x4 mesh")
@pytest.mark.parametrize("fused, ring", [("", "1"), ("gdn_core", "0"), ("gdn_core", ""), ("gdn_core", "1")])
def test_partition_b_open_passes_the_ring(monkeypatch, fused, ring):
    monkeypatch.setenv("QWEN38_FUSED", fused)
    monkeypatch.setenv(gdn_core.RING_ENV, ring)
    monkeypatch.delenv(gdn_core.WORKER_L1_ENV, raising=False)
    monkeypatch.setenv("QWEN38_FUSED_OFF", "" if fused else "gdn_core")
    profile = SimpleNamespace(
        host="h",
        partition="b",
        system_mesh_local_shape=(1, 4),
        route=(0, 1, 2, 3),
        route_nodes=(0, 1, 2, 3),
        derive_route=True,
    )
    descriptor = SimpleNamespace(local_shape=lambda: (1, 4), all_local=lambda: True)
    monkeypatch.setattr(ttnn, "GetNumAvailableDevices", lambda: 4)
    monkeypatch.setattr(ttnn, "get_num_pcie_devices", lambda: 4)
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: 4)
    monkeypatch.setattr(ttnn._ttnn.multi_device, "SystemMeshDescriptor", lambda: descriptor)
    monkeypatch.setattr(session, "resolve_route", lambda p: (p, {"chips_with_mmio": [0, 1, 2, 3]}))
    monkeypatch.setattr(session.hardware_profiles, "verify_inherited_locks", lambda p: {})
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda *a, **k: None)
    calls = []
    wrapper = inspect.signature(ttnn.open_mesh_device)

    def fake_open(**kwargs):
        wrapper.bind(**kwargs)  # every keyword is one ttnn.open_mesh_device takes
        calls.append(kwargs)
        raise _Opened

    monkeypatch.setattr(ttnn, "open_mesh_device", fake_open)
    with pytest.raises(_Opened):  # allow-pytest.raises: the fake open's own marker
        session.open_partition_b_mesh(lambda name: None, profile)
    (kwargs,) = calls
    if fused and ring != "0":
        assert kwargs["worker_l1_size"] == 1_411_136
        assert isinstance(kwargs["worker_l1_size"], int) and 0 < kwargs["worker_l1_size"] < 1_572_864
    else:
        assert "worker_l1_size" not in kwargs
