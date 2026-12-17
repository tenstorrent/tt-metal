# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole host RDMA publication, attachment and shutdown, without a model."""

import json
import os
import subprocess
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


def test_disabled_and_missing_channel(publisher, monkeypatch, tmp_path, expect_error):
    monkeypatch.delenv(rdma.MAP_DIR_ENV)
    with rdma.HostRdmaServices(None) as services:
        assert not services.enabled
        assert services.read_completions(0) == []
    monkeypatch.setenv(rdma.MAP_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(rdma.FABRIC_HOST_RDMA_ENV)
    with expect_error(RuntimeError, "no host_rdma channel"):
        rdma.HostRdmaServices(None)
    publisher.assert_not_called()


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


def test_exclusive_map_and_exception_cleanup(publisher, tmp_path, expect_error):
    with expect_error(ValueError, "runner failed"):
        with rdma.HostRdmaServices(None, rank=3) as first:
            with expect_error(FileExistsError, "Host RDMA map already exists"):
                rdma.HostRdmaServices(None, rank=3)
            publisher.assert_called_once()
            assert first.map_path.exists()
            raise ValueError("runner failed")
    publisher.return_value.stop.assert_called_once()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True)
def test_published_map_and_counters(bh_2d_mesh_device, tmp_path, monkeypatch):
    """Use the standalone driver as a second process, keeping both replicated DRAM buffers alive."""
    mesh = bh_2d_mesh_device
    if os.getenv(rdma.FABRIC_HOST_RDMA_ENV) != "1":
        pytest.skip("Set TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 before opening the mesh")
    monkeypatch.setenv(rdma.MAP_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(rdma.DOMAIN_ENV, "3")
    driver = Path(os.environ["TT_METAL_HOME"]) / "build/test/tt_metal/tt_fabric/host_rdma_driver"
    plan = tmp_path / "plan.json"

    def run(phase, *, error=None):
        result = subprocess.run(
            [driver, "--map", tmp_path, "--cross-phase", phase, "--cross-dir", tmp_path],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if error is None:
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            assert result.returncode != 0
            assert error in result.stderr

    for _ in range(2):
        with rdma.HostRdmaServices(mesh, rank=0) as services:
            chips = json.loads(services.map_path.read_text())["chips"]
            assert len(chips) == mesh.get_num_devices() >= 2
            assert all(chip["domain"] == 3 for chip in chips.values())
            assert not any(map(any, services.read_completions(3)))

            # Resolve view 0 of the destination on every chip. Both buffers use the same interleaving.
            shape = ttnn.Shape([1, 1, 1024, 1024])
            src = ttnn.full(shape, 1.0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
            dst = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.synchronize_device(mesh)
            writes = [
                dict(
                    dst_asic=int(asic),
                    dst_node=f"{chip['mesh']}:{chip['chip']}",
                    dst_noc_addr=dst.buffer_address(),
                    bytes=16384,
                    flow=i,
                )
                for i, (asic, chip) in enumerate(chips.items())
            ]
            plan.write_text(json.dumps(writes))
            run("prepare")
            writes = json.loads(plan.read_text())
            for i, write in enumerate(writes):
                peer = writes[i - 1]
                write.update(
                    src_asic=peer["dst_asic"],
                    src_x=peer["dst_x"],
                    src_y=peer["dst_y"],
                    src_addr=peer["dst_addr"] + src.buffer_address() - dst.buffer_address(),
                )

            # Exercise shared flows and a second client attaching after the first has drained.
            plan.write_text(json.dumps(writes + [writes[0]]))
            run("post")
            run("verify")
            rows = services.read_completions(3)
            assert len(rows) == len(chips)
            for i, row in enumerate(rows):
                assert row[i] == sum(row) == (2 if i == 0 else 1)

            # One fewer planned write must fail even though the destination data still matches.
            plan.write_text(json.dumps(writes))
            run("verify", error="2 completions, expected 1")
            # Simulate a remote rank with a self-consistent map but a different DRAM seat.
            remote = next(iter(chips.values()))
            remote["service"]["y"] += 1
            remote["completions"]["y"] += 1
            bad_map = tmp_path / "fabric_rdma.remote.json"
            bad_map.write_text(json.dumps({"chips": {"0": remote}}))
            run("verify", error="inconsistent host_rdma completion placement")
            bad_map.unlink()
        services.stop()
        assert not services.map_path.exists()
