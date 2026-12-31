# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import errno
import os
from contextlib import ExitStack

import pytest
import ttnn


def test_cluster_get_cluster_type(default_context_process):
    """Test getting cluster type returns a valid enum value"""
    print(
        default_context_process(
            """
            import pytest
            import ttnn

            with pytest.warns(FutureWarning, match="ttnn.cluster.get_cluster_type is deprecated"):
                cluster_type = ttnn.cluster.get_cluster_type()

            # Verify it's a ClusterType enum instance
            assert hasattr(cluster_type, "name"), "Expected cluster_type to be an enum with name attribute"
            assert hasattr(cluster_type, "value"), "Expected cluster_type to be an enum with value attribute"

            # Verify string representation works
            str_repr = str(cluster_type)
            assert "ClusterType" in str_repr, f"Unexpected string representation: {str_repr}"

            print(f"Detected cluster type: {cluster_type}")
            """
        )
    )


def test_cluster_serialize_descriptor(metal_env, tmp_path, monkeypatch):
    """Test cluster descriptor serialization on MetalEnv."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    descriptor_path = metal_env.serialize_cluster_descriptor()
    assert isinstance(descriptor_path, str), "Expected string path from serialize_cluster_descriptor"
    assert len(descriptor_path) > 0, "Expected non-empty path"
    assert os.path.isfile(descriptor_path), f"Expected serialized file at {descriptor_path}"
    assert os.path.commonpath([str(tmp_path), descriptor_path]) == str(tmp_path)
    print(f"Cluster descriptor saved to: {descriptor_path}")


def test_cluster_serialize_descriptor_deprecated(default_context_process, tmp_path, monkeypatch):
    """Test deprecated ttnn.cluster.serialize_cluster_descriptor warns and still returns a path."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    print(
        default_context_process(
            """
            import os
            import pytest
            import ttnn

            with pytest.warns(FutureWarning, match="ttnn.cluster.serialize_cluster_descriptor is deprecated"):
                descriptor_path = ttnn.cluster.serialize_cluster_descriptor()

            assert isinstance(descriptor_path, str), "Expected string path from serialize_cluster_descriptor"
            assert len(descriptor_path) > 0, "Expected non-empty path"
            assert os.path.isfile(descriptor_path), f"Expected serialized file at {descriptor_path}"
            print(f"Cluster descriptor saved to: {descriptor_path}")
            """
        )
    )


def _has_no_access(address, size):
    """Check whether a private, inaccessible mapping covers the entire range."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            span, perms = line.split()[:2]
            start, end = (int(x, 16) for x in span.split("-"))
            if start <= address and address + size <= end:
                return perms == "---p"
    return False


@pytest.fixture
def dmabuf_device_id(device):
    if os.environ.get("TT_METAL_SIMULATOR"):
        pytest.skip("Whole-bank dma-buf tests require a silicon device")
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("Whole-bank dma-buf tests require Blackhole")
    device_id = device.get_device_ids()[0]
    try:
        ttnn._ttnn.operations.experimental.DramBankDmabuf(device, device_id, 0).close()
    except RuntimeError as error:
        # Skip when the driver is too old or no RDMA port is active, as UMD's own dma-buf tests do.
        if "dma-buf requires KMD" in str(error) or "dma-buf requires an active RDMA NIC" in str(error):
            pytest.skip(str(error))
        raise
    return device_id


def test_export_dram_bank_dmabuf(device, dmabuf_device_id):
    banks = ttnn.cluster.get_dram_bank_table(dmabuf_device_id)
    assert banks
    for entry in banks:
        with ttnn._ttnn.operations.experimental.DramBankDmabuf(device, dmabuf_device_id, entry["bank_id"]) as bank:
            fd, address, size = bank.fd, bank.address, bank.size
            assert os.readlink(f"/proc/self/fd/{fd}").startswith("/dmabuf:")
            assert os.lseek(fd, 0, os.SEEK_END) == size == entry["bank_size"]
            assert _has_no_access(address, size)
        assert bank.fd == -1
        assert not os.path.exists(f"/proc/self/fd/{fd}")
        assert not _has_no_access(address, size)
        bank.close()  # A second close does nothing.


def test_blackhole_dmabuf_window_exhaustion(device, dmabuf_device_id, expect_error):
    def export_bank():
        return ttnn._ttnn.operations.experimental.DramBankDmabuf(device, dmabuf_device_id, 0)

    with ExitStack() as windows:
        # Keep seven of Blackhole's eight large windows busy throughout.
        for _ in range(7):
            windows.enter_context(export_bank())

        with export_bank():
            with expect_error(RuntimeError, f"byte TLB window to export as a dma-buf: {os.strerror(errno.ENOMEM)}"):
                export_bank()

        # Closing just the eighth export must make its window available again.
        export_bank().close()


def test_export_dram_bank_dmabuf_rejects_unknown_bank(device, expect_error):
    device_id = device.get_device_ids()[0]
    num_banks = len(ttnn.cluster.get_dram_bank_table(device_id))
    with expect_error(RuntimeError, "does not exist"):
        ttnn._ttnn.operations.experimental.DramBankDmabuf(device, device_id, num_banks)
