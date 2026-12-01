# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU test of tt/fabric_compat.routing_plane_connection: the MeshDevice is passed first only when the loaded ttnn's
setup_routing_plane_connection signature starts with mesh_device."""
import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fabric_compat as FC


def _fake(doc):
    calls = []

    def f(*a):
        calls.append(a)
        return [7]

    f.__doc__ = doc
    return f, calls


def _run(monkeypatch, doc):
    f, calls = _fake(doc)
    monkeypatch.setattr(ttnn, "setup_routing_plane_connection", f)
    monkeypatch.setattr(FC, "_NEEDS_MD", None)
    assert FC.routing_plane_connection("MD", "src", ["d"], [1], "prog", 3, "core") == [7]
    return calls[0]


def test_new_api_gets_the_mesh_device_first(monkeypatch):
    a = _run(
        monkeypatch,
        "setup_routing_plane_connection(mesh_device: ttnn._ttnn.multi_device.MeshDevice, src_fabric_node_id: ...)",
    )
    assert a == ("MD", "src", ["d"], [1], "prog", 3, "core")


def test_old_api_does_not(monkeypatch):
    a = _run(
        monkeypatch,
        "setup_routing_plane_connection(src_fabric_node_id: ttnn._ttnn.fabric.FabricNodeId, dst_nodes: ...)",
    )
    assert a == ("src", ["d"], [1], "prog", 3, "core")
