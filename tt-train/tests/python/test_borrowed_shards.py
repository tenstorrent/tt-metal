# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ttml.core.distributed.borrowed_shards_to_device and borrowed_shards_host."""

import gc
import weakref

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml


def _bf16_u16(shape, seed):
    """Random bf16 values as both float32 reference and C-contiguous uint16 bit-pattern view."""
    arr_bf16 = np.random.default_rng(seed).uniform(-2.0, 2.0, shape).astype(ml_dtypes.bfloat16)
    arr_u16 = np.ascontiguousarray(arr_bf16.view(np.uint16))
    return arr_u16, arr_bf16.astype(np.float32)


def _to_f32(t):
    return ttnn.to_torch(t).float().numpy()


@pytest.mark.requires_device
@pytest.mark.parametrize("memory_config", [None, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_borrowed_shards_to_device_round_trip(memory_config):
    """Uploading a borrowed uint16 bf16 array preserves every bit and honors memory_config."""
    u16, want = _bf16_u16((1, 1, 32, 64), seed=7)
    dev = ttml.core.distributed.borrowed_shards_to_device([u16], memory_config=memory_config)
    assert dev.layout == ttnn.Layout.ROW_MAJOR
    assert dev.dtype == ttnn.DataType.BFLOAT16
    if memory_config is not None:
        assert dev.memory_config() == memory_config
    np.testing.assert_array_equal(_to_f32(dev), want)


@pytest.mark.requires_device
def test_borrowed_shards_host_is_zero_copy():
    """Mutating the backing numpy array before copy_host_to_device_tensor changes what lands on device."""
    u16, _ = _bf16_u16((1, 1, 32, 64), seed=11)
    host = ttml.core.distributed.borrowed_shards_host([u16])
    device = ttml.autograd.AutoContext.get_instance().get_device()
    dst = ttnn.empty((1, 1, 32, 64), dtype=ttnn.DataType.BFLOAT16, layout=ttnn.Layout.ROW_MAJOR, device=device)

    # Overwrite the numpy buffer in place AFTER creating the borrowed host tensor: a copy would miss this write.
    u16_after, want_after = _bf16_u16((1, 1, 32, 64), seed=19)
    u16[...] = u16_after
    ttnn.copy_host_to_device_tensor(host, dst)
    ttnn.synchronize_device(device)
    np.testing.assert_array_equal(_to_f32(dst), want_after)


@pytest.mark.requires_device
def test_borrowed_shards_host_pins_backing_array():
    """The returned host tensor pins its backing numpy array so dropping the Python reference is safe."""
    u16, want = _bf16_u16((1, 1, 32, 64), seed=23)
    owner_ref = weakref.ref(u16)
    host = ttml.core.distributed.borrowed_shards_host([u16])
    del u16
    gc.collect()
    assert owner_ref() is not None, "Borrowed host tensor must retain its backing ndarray"

    device = ttml.autograd.AutoContext.get_instance().get_device()
    dst = ttnn.empty((1, 1, 32, 64), dtype=ttnn.DataType.BFLOAT16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    ttnn.copy_host_to_device_tensor(host, dst)
    ttnn.synchronize_device(device)
    np.testing.assert_array_equal(_to_f32(dst), want)


@pytest.mark.requires_device
def test_borrowed_shards_accepts_readonly_buffer():
    """Read-only C-contiguous uint16 arrays (e.g. mmap/bytes) work without copying."""
    u16, want = _bf16_u16((1, 1, 32, 64), seed=29)
    ro = np.frombuffer(u16.tobytes(), dtype=np.uint16).reshape(u16.shape)
    assert not ro.flags["WRITEABLE"]
    dev = ttml.core.distributed.borrowed_shards_to_device([ro])
    np.testing.assert_array_equal(_to_f32(dev), want)


@pytest.mark.requires_device
def test_borrowed_shards_rejects_bad_inputs(expect_error):
    """Empty list, wrong shard count, 0-D scalars, and zero-element arrays raise ValueError."""
    u16, _ = _bf16_u16((1, 1, 32, 32), seed=1)
    with expect_error(ValueError, "must not be empty"):
        ttml.core.distributed.borrowed_shards_to_device([])
    with expect_error(ValueError, "must not be empty"):
        ttml.core.distributed.borrowed_shards_host([])
    with expect_error(ValueError, "expected one shard per mesh device"):
        ttml.core.distributed.borrowed_shards_host([u16, u16])
    scalar = np.array(0x3F80, dtype=np.uint16)
    with expect_error(ValueError, "rank >= 1"):
        ttml.core.distributed.borrowed_shards_host([scalar])
    empty = np.zeros((1, 1, 0, 32), dtype=np.uint16)
    with expect_error(ValueError, "zero elements"):
        ttml.core.distributed.borrowed_shards_host([empty])
    # Strided (non-C-contiguous) and wrong-dtype arrays must be rejected without implicit copy/conversion.
    strided = np.zeros((1, 1, 32, 64), dtype=np.uint16)[..., ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    with expect_error(ValueError, "C-contiguous uint16"):
        ttml.core.distributed.borrowed_shards_host([strided])
    with expect_error(ValueError, "C-contiguous uint16"):
        ttml.core.distributed.borrowed_shards_to_device([strided])
    wrong_dtype = np.zeros((1, 1, 32, 32), dtype=np.float32)
    with expect_error(ValueError, "C-contiguous uint16"):
        ttml.core.distributed.borrowed_shards_host([wrong_dtype])
    with expect_error(ValueError, "C-contiguous uint16"):
        ttml.core.distributed.borrowed_shards_to_device([wrong_dtype])
    misaligned = np.ndarray((1, 1, 32, 64), dtype=np.uint16, buffer=bytearray(1 * 1 * 32 * 64 * 2 + 1), offset=1)
    with expect_error(ValueError, "aligned to"):
        ttml.core.distributed.borrowed_shards_host([misaligned])
    with expect_error(ValueError, "aligned to"):
        ttml.core.distributed.borrowed_shards_to_device([misaligned])


@pytest.mark.requires_device
def test_borrowed_shards_per_device_on_mesh(tp_mesh, expect_error):
    """Each device on a 1x2 mesh receives its own shard in row-major coordinate order, and shape mismatches fail."""
    u0, want0 = _bf16_u16((1, 1, 32, 64), seed=31)
    u1, want1 = _bf16_u16((1, 1, 32, 64), seed=32)

    dev = ttml.core.distributed.borrowed_shards_to_device([u0, u1])
    shards = [_to_f32(s) for s in ttnn.get_device_tensors(dev.cpu())]
    assert len(shards) == 2
    np.testing.assert_array_equal(shards[0], want0)
    np.testing.assert_array_equal(shards[1], want1)

    # borrowed_shards_host + copy_host_to_device_tensor on the 1x2 mesh.
    host = ttml.core.distributed.borrowed_shards_host([u0, u1])
    device = ttml.autograd.AutoContext.get_instance().get_device()
    dst = ttnn.empty((1, 1, 32, 64), dtype=ttnn.DataType.BFLOAT16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    ttnn.copy_host_to_device_tensor(host, dst)
    ttnn.synchronize_device(device)
    dst_shards = [_to_f32(s) for s in ttnn.get_device_tensors(dst.cpu())]
    np.testing.assert_array_equal(dst_shards[0], want0)
    np.testing.assert_array_equal(dst_shards[1], want1)

    # Same element count (64) but different per-dimension shapes must still be rejected.
    a, _ = _bf16_u16((1, 1, 2, 32), seed=33)
    b, _ = _bf16_u16((1, 1, 4, 16), seed=34)
    with expect_error(ValueError, "shape differs"):
        ttml.core.distributed.borrowed_shards_host([a, b])
