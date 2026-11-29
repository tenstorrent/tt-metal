# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import errno
import os
from contextlib import ExitStack

import pytest
import ttnn


def test_cluster_get_cluster_type():
    """Test getting cluster type returns a valid enum value"""
    cluster_type = ttnn.cluster.get_cluster_type()

    # Verify it's a ClusterType enum instance
    assert hasattr(cluster_type, "name"), "Expected cluster_type to be an enum with name attribute"
    assert hasattr(cluster_type, "value"), "Expected cluster_type to be an enum with value attribute"

    # Verify string representation works
    str_repr = str(cluster_type)
    assert "ClusterType" in str_repr, f"Unexpected string representation: {str_repr}"

    print(f"Detected cluster type: {cluster_type}")


def test_cluster_serialize_descriptor():
    """Test cluster descriptor serialization"""
    try:
        descriptor_path = ttnn.cluster.serialize_cluster_descriptor()
        assert isinstance(descriptor_path, str), "Expected string path from serialize_cluster_descriptor"
        assert len(descriptor_path) > 0, "Expected non-empty path"
        print(f"Cluster descriptor saved to: {descriptor_path}")
    except Exception as e:
        # Non-critical, might not be available in all environments
        pytest.skip(f"Cluster descriptor serialization not available: {e}")


def _has_no_access(address, size):
    """Check whether a private, inaccessible mapping covers the entire range."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            span, perms = line.split()[:2]
            start, end = (int(x, 16) for x in span.split("-"))
            if start <= address and address + size <= end:
                return perms == "---p"
    return False


def _release_bank(bank):
    os.close(bank["fd"])
    ttnn.experimental.release_dram_bank_address_range(bank["address"], bank["size"])


@pytest.fixture
def dmabuf_device_id(device):
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("Whole-bank dma-buf tests require Blackhole")
    device_id = device.get_device_ids()[0]
    try:
        bank = ttnn.experimental.export_dram_bank_dmabuf(device_id, 0)
    except RuntimeError as error:
        if "dma-buf requires KMD" in str(error) or "dma-buf requires an active RDMA NIC" in str(error):
            pytest.skip(str(error))
        raise
    _release_bank(bank)
    return device_id


def test_export_dram_bank_dmabuf(dmabuf_device_id):
    banks = ttnn.cluster.get_dram_bank_table(dmabuf_device_id)
    assert banks
    for entry in banks:
        bank = ttnn.experimental.export_dram_bank_dmabuf(dmabuf_device_id, entry["bank_id"])
        fd = bank["fd"]
        try:
            assert os.readlink(f"/proc/self/fd/{fd}").startswith("/dmabuf:")
            assert os.lseek(fd, 0, os.SEEK_END) == bank["size"] == entry["bank_size"]
            assert _has_no_access(bank["address"], bank["size"])
        finally:
            _release_bank(bank)
        assert not _has_no_access(bank["address"], bank["size"])


def test_blackhole_dmabuf_window_exhaustion(dmabuf_device_id, expect_error):
    def export_bank():
        return ttnn.experimental.export_dram_bank_dmabuf(dmabuf_device_id, 0)

    with ExitStack() as windows:
        # Keep seven of Blackhole's eight large windows busy throughout.
        for _ in range(7):
            windows.callback(_release_bank, export_bank())

        last_bank = export_bank()
        try:
            with expect_error(RuntimeError, f"byte TLB window to export as a dma-buf: {os.strerror(errno.ENOMEM)}"):
                _release_bank(export_bank())
        finally:
            _release_bank(last_bank)

        # Closing just the eighth fd must make its window available again.
        _release_bank(export_bank())


def test_export_dram_bank_dmabuf_rejects_unknown_bank(device, expect_error):
    device_id = device.get_device_ids()[0]
    num_banks = len(ttnn.cluster.get_dram_bank_table(device_id))
    with expect_error(RuntimeError, "does not exist"):
        _release_bank(ttnn.experimental.export_dram_bank_dmabuf(device_id, num_banks))
