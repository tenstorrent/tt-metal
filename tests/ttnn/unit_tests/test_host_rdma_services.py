# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host RDMA map publication, lifecycle and the private Python binding."""

import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import ttnn
from ttnn import _host_rdma_services as rdma


@pytest.fixture
def publisher(monkeypatch, tmp_path):
    monkeypatch.setenv(rdma.MAP_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(rdma.FABRIC_HOST_RDMA_ENV, "1")
    start = Mock()
    start.return_value.chips.return_value = []
    monkeypatch.setattr(ttnn._ttnn.fabric, "start_host_rdma_services", start)
    return start


def test_failed_publication_stops_and_allows_retry(publisher, tmp_path, expect_error):
    with patch.object(os, "link", side_effect=PermissionError("publish")), expect_error(PermissionError, "publish"):
        rdma.HostRdmaServices(None)
    publisher.return_value.stop.assert_called_once()
    assert not list(tmp_path.iterdir())
    with rdma.HostRdmaServices(None) as services:
        assert services.map_path.exists()
    assert not list(tmp_path.iterdir())


def test_failed_unlink_stops_and_retries_removal(publisher, expect_error):
    services = rdma.HostRdmaServices(None)
    with patch.object(Path, "unlink", side_effect=PermissionError("unlink")), expect_error(PermissionError, "unlink"):
        services.stop()
    publisher.return_value.stop.assert_called_once()
    assert not services.enabled
    assert services.map_path.exists()
    services.stop()
    assert not services.map_path.exists()
    publisher.return_value.stop.assert_called_once()


@pytest.mark.parametrize("redirect", ["chdir", "symlink"])
def test_stop_removes_map_from_original_directory(publisher, tmp_path, monkeypatch, redirect):
    original, other = tmp_path / "original", tmp_path / "other"
    original.mkdir()
    other.mkdir()
    if redirect == "chdir":
        monkeypatch.chdir(original)
        monkeypatch.setenv(rdma.MAP_DIR_ENV, ".")
    else:
        current = tmp_path / "current"
        current.symlink_to(original)
        monkeypatch.setenv(rdma.MAP_DIR_ENV, str(current))
    with rdma.HostRdmaServices(None) as services:
        name = services.map_path.name
        assert (original / name).exists()
        (other / name).write_text("unrelated")
        if redirect == "chdir":
            monkeypatch.chdir(other)
        else:
            current.unlink()
            current.symlink_to(other)
    assert not (original / name).exists()
    assert (other / name).read_text() == "unrelated"


def test_duplicate_rank_preserves_first_map(publisher, expect_error):
    with rdma.HostRdmaServices(None, rank=3) as first:
        with expect_error(FileExistsError, "Host RDMA map already exists"):
            rdma.HostRdmaServices(None, rank=3)
        publisher.assert_called_once()
        assert first.map_path.exists()


def test_map_keeps_completion_row_order(publisher):
    # Sorting the JSON keys would silently associate each native row with the wrong ASIC.
    publisher.return_value.read_completions.return_value = [[1], [2], [3]]
    with patch.object(rdma, "fabric_rdma_map", return_value={"chips": {"42": {}, "7": {}, "10": {}}}):
        with rdma.HostRdmaServices(None) as services:
            chips = json.loads(services.map_path.read_text())["chips"]
            rows = services.read_completions(0)
            assert dict(zip(chips, rows, strict=True)) == {"42": [1], "7": [2], "10": [3]}


def test_clear_transfers_reaches_the_services(publisher):
    with rdma.HostRdmaServices(None) as services:
        services.clear_transfers()
        publisher.return_value.clear_transfers.assert_called_once_with()
    services.clear_transfers()  # stopped: nothing to clear
    publisher.return_value.clear_transfers.assert_called_once_with()


@pytest.mark.skipif(os.getenv(rdma.FABRIC_HOST_RDMA_ENV) != "1", reason="Enable host RDMA before opening the mesh")
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True)
def test_publish_and_restart_on_open_mesh(bh_2d_mesh_device, tmp_path, monkeypatch):
    monkeypatch.setenv(rdma.MAP_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(rdma.DOMAIN_ENV, "3")
    for _ in range(2):
        with rdma.HostRdmaServices(bh_2d_mesh_device, rank=0) as services:
            chips = json.loads(services.map_path.read_text())["chips"]
            native = services._handle.chips()
            assert len(chips) == bh_2d_mesh_device.get_num_devices()
            assert list(chips) == [str(chip.asic_id) for chip in native]
            for chip, row in zip(native, services.read_completions(3), strict=True):
                entry = chips[str(chip.asic_id)]
                assert entry["domain"] == 3
                assert entry["completions"] == {
                    "x": chip.completions_x,
                    "y": chip.completions_y,
                    "addr": chip.completions_addr,
                    "slots": chip.completion_slots,
                    "flows": chip.flows_per_slot,
                    "own_slot": chip.own_domain_slot,
                }
                assert row == [0] * chip.flows_per_slot
        assert not services.map_path.exists()
