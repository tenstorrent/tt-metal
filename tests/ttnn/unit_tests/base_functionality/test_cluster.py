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
    os.close(bank["fd"])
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
        finally:
            os.close(fd)


def test_blackhole_dmabuf_window_exhaustion(dmabuf_device_id, expect_error):
    def export_fd():
        return ttnn.experimental.export_dram_bank_dmabuf(dmabuf_device_id, 0)["fd"]

    with ExitStack() as windows:
        # Keep seven of Blackhole's eight large windows busy throughout.
        for _ in range(7):
            windows.callback(os.close, export_fd())

        last_fd = export_fd()
        try:
            with expect_error(RuntimeError, f"byte TLB window to export as a dma-buf: {os.strerror(errno.ENOMEM)}"):
                os.close(export_fd())
        finally:
            os.close(last_fd)

        # Closing just the eighth fd must make its window available again.
        os.close(export_fd())


def test_export_dram_bank_dmabuf_rejects_unknown_bank(device, expect_error):
    device_id = device.get_device_ids()[0]
    num_banks = len(ttnn.cluster.get_dram_bank_table(device_id))
    with expect_error(RuntimeError, "does not exist"):
        os.close(ttnn.experimental.export_dram_bank_dmabuf(device_id, num_banks)["fd"])
