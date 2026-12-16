# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn._host_rdma_services without a device: the native module is a stand-in."""

import json
from types import SimpleNamespace

import pytest

from ttnn._host_rdma_services import DOMAIN_ENV, FABRIC_HOST_RDMA_ENV, MAP_DIR_ENV, HostRdmaServices, map_file_name


def _chip(asic_id, chip_id):
    return SimpleNamespace(
        asic_id=asic_id,
        domain=5,
        mesh_id=0,
        chip_id=chip_id,
        service_x=17,
        service_y=12,
        service_on_dram=True,
        service_l1_noc_offset=0x10000000,
        layout_addr=0x4000,
        dram_read_alignment=64,
        dram_cores=[(17, 12), (18, 12)],
        entries={f"0:{1 - chip_id}": [0, 1]},
        domains={5: 0},
        sources={5: 0},
        completions_x=17,
        completions_y=12,
        completions_addr=0x9C40,
        completion_slots=36,
        flows_per_slot=32,
        own_domain_slot=0,
    )


class _Handle:
    def __init__(self):
        self.stopped = 0

    def chips(self):
        return [_chip(0xA0, 0), _chip(0xA1, 1)]

    def describe(self):
        return "2 service(s)"

    def read_completions(self, source):
        return [[source] * 32, [source + 1] * 32]

    def stop(self):
        self.stopped += 1


class _Native:
    def __init__(self):
        self.handle = _Handle()
        self.started = []

    def start_host_rdma_services(self, mesh_device, domain):
        self.started.append((mesh_device, domain))
        return self.handle


def test_off_without_map_dir(monkeypatch):
    monkeypatch.delenv(MAP_DIR_ENV, raising=False)
    native = _Native()
    services = HostRdmaServices("mesh", native=native)
    assert not services.enabled
    assert services.map_path is None
    assert native.started == []
    assert services.read_completions(0) == []
    services.stop()


def test_needs_the_fabric_host_rdma_channel(monkeypatch, tmp_path, expect_error):
    monkeypatch.setenv(MAP_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(FABRIC_HOST_RDMA_ENV, raising=False)
    native = _Native()
    with expect_error(RuntimeError, FABRIC_HOST_RDMA_ENV):
        HostRdmaServices("mesh", native=native)
    assert native.started == []


@pytest.mark.parametrize("rank", [None, 3])
def test_writes_the_map_and_removes_it_on_stop(monkeypatch, tmp_path, rank):
    monkeypatch.setenv(MAP_DIR_ENV, str(tmp_path / "maps"))
    monkeypatch.setenv(FABRIC_HOST_RDMA_ENV, "1")
    monkeypatch.setenv(DOMAIN_ENV, "5")
    native = _Native()
    with HostRdmaServices("mesh", rank=rank, native=native, host="galaxy-7") as services:
        assert services.enabled
        assert native.started == [("mesh", 5)]
        assert services.map_path == tmp_path / "maps" / map_file_name("galaxy-7", rank)
        doc = json.loads(services.map_path.read_text())
        assert set(doc) == {"chips"}
        assert set(doc["chips"]) == {str(0xA0), str(0xA1)}
        chip = doc["chips"][str(0xA1)]
        assert chip["domain"] == 5 and chip["mesh"] == 0 and chip["chip"] == 1
        assert chip["service"] == {
            "x": 17,
            "y": 12,
            "on_dram": True,
            "l1_noc_offset": 0x10000000,
            "layout": 0x4000,
            "dram_read_alignment": 64,
            "dram_cores": [[17, 12], [18, 12]],
            "entries": {"0:0": [0, 1]},
            "domains": {"5": 0},
            "sources": {"5": 0},
        }
        assert "counters" not in chip
        assert "scratch" not in chip
        assert chip["completions"] == {
            "x": 17,
            "y": 12,
            "addr": 0x9C40,
            "slots": 36,
            "flows": 32,
            "own_slot": 0,
        }
        assert services.read_completions(5) == [[5] * 32, [6] * 32]
        map_path = services.map_path
    assert not map_path.exists()
    assert native.handle.stopped == 1
    services.stop()
    assert native.handle.stopped == 1


def test_map_file_names():
    assert map_file_name("h", None) == "fabric_rdma.h.json"
    assert map_file_name("h", 0) == "fabric_rdma.h.r0.json"


def test_domain_defaults_to_zero(monkeypatch, tmp_path):
    monkeypatch.setenv(MAP_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(FABRIC_HOST_RDMA_ENV, "1")
    monkeypatch.delenv(DOMAIN_ENV, raising=False)
    native = _Native()
    with HostRdmaServices("mesh", native=native, host="h"):
        assert native.started == [("mesh", 0)]
