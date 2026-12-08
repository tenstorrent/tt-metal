# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttnn.host_tensor_from_bytes(buffer, tensor_spec)`` wraps a Python byte buffer as a host tensor without copying it.

numpy cannot export a bfloat16 array through DLPack or the buffer protocol, and the ndarray constructor converts
values rather than reinterpreting bytes, so bytes that already are a tensor's storage (a checkpoint's row-major
shards, say) had no zero-copy way onto the host side. ``host_tensor_from_bytes`` reinterprets the bytes under the given spec
and pins the Python object for as long as the tensor's buffer lives.
"""

import gc
import weakref

import numpy as np
import torch

import ttnn


def _spec(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, ttnn.DRAM_MEMORY_CONFIG)


def _bf16_bytes(tensor):
    """The bfloat16 bytes of a contiguous torch tensor, as a flat uint8 array sharing its memory."""
    return tensor.contiguous().view(torch.int16).numpy().view(np.uint8).reshape(-1)


def test_host_tensor_from_bytes_reinterprets_the_bytes_without_copying():
    shape = (1, 1, 64, 32)
    expected = torch.randn(shape).to(torch.bfloat16)
    raw = _bf16_bytes(expected)

    tensor = ttnn.host_tensor_from_bytes(raw, _spec(shape))

    assert list(tensor.shape) == list(shape)
    assert tensor.dtype == ttnn.bfloat16
    assert tensor.layout == ttnn.ROW_MAJOR_LAYOUT
    torch.testing.assert_close(ttnn.to_torch(tensor), expected, rtol=0, atol=0)
    view = np.from_dlpack(tensor.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
    assert view.ctypes.data == raw.ctypes.data, "the tensor borrows the buffer rather than copying it"


def test_host_tensor_from_bytes_pins_the_buffer_and_releases_it_with_the_tensor():
    shape = (1, 1, 32, 32)

    def build():
        source = torch.randn(shape).to(torch.bfloat16)
        raw = _bf16_bytes(source)  # the array handed to the binding is what the pin holds
        return ttnn.host_tensor_from_bytes(raw, _spec(shape)), source.clone(), weakref.ref(raw)

    # After build() the only reference to the raw array is the tensor's pin. Reading the values back would most
    # likely pass even without a pin (a freed block keeps its bytes until reused), so the weak reference is the
    # assertion: alive while the tensor is, dead once it is gone.
    tensor, expected, raw_ref = build()
    gc.collect()
    assert raw_ref() is not None, "the tensor pins the buffer"
    torch.testing.assert_close(ttnn.to_torch(tensor), expected, rtol=0, atol=0)

    del tensor
    gc.collect()
    assert raw_ref() is None, "the pin is released with the tensor"


def test_host_tensor_from_bytes_borrows_read_only_buffers():
    """A checkpoint's bytes arrive as an immutable ``bytes`` object; the binding borrows them without a copy."""
    shape = (1, 1, 32, 32)
    expected = torch.randn(shape).to(torch.bfloat16)
    payload = _bf16_bytes(expected).tobytes()
    frozen = np.frombuffer(payload, dtype=np.uint8)
    assert not frozen.flags.writeable, "precondition: a read-only input"

    for raw in (frozen, memoryview(payload)):
        tensor = ttnn.host_tensor_from_bytes(raw, _spec(shape))
        torch.testing.assert_close(ttnn.to_torch(tensor), expected, rtol=0, atol=0)
        view = np.from_dlpack(tensor.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
        assert view.ctypes.data == frozen.ctypes.data, f"{type(raw).__name__}: borrowed, not copied"


def test_host_tensor_from_bytes_checks_dtype_shape_and_size(expect_error):
    shape = (1, 1, 32, 32)
    raw = _bf16_bytes(torch.zeros(shape, dtype=torch.bfloat16))

    # Every message from the binding starts with its name, which contains "bytes", so the size errors are matched on
    # "needs" to tell them from the shape ones.
    with expect_error(RuntimeError, "uint8"):
        ttnn.host_tensor_from_bytes(raw.view(np.uint16), _spec(shape))
    with expect_error(RuntimeError, "uint8"):
        ttnn.host_tensor_from_bytes(raw.reshape(32, 64), _spec(shape))
    # The right number of elements, but every other byte: without the stride check the first 2048 bytes would be
    # read as the tensor, silently.
    with expect_error(RuntimeError, "uint8"):
        ttnn.host_tensor_from_bytes(np.zeros(2 * raw.nbytes, dtype=np.uint8)[::2], _spec(shape))
    with expect_error(RuntimeError, "needs"):
        ttnn.host_tensor_from_bytes(raw[:-2], _spec(shape))
    # The right bytes at an odd address cannot be read as bfloat16 in place.
    with expect_error(RuntimeError, "not aligned"):
        ttnn.host_tensor_from_bytes(np.zeros(raw.nbytes + 1, dtype=np.uint8)[1:], _spec(shape))

    # A TILE tensor takes its padded bytes: [1, 1, 1, 32] is one 32x32 tile.
    tile_spec = _spec((1, 1, 1, 32), layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "needs"):
        ttnn.host_tensor_from_bytes(_bf16_bytes(torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16)), tile_spec)
    tile = ttnn.host_tensor_from_bytes(np.zeros(32 * 32 * 2, dtype=np.uint8), tile_spec)
    assert list(tile.shape) == [1, 1, 1, 32]
    assert list(tile.padded_shape) == [1, 1, 32, 32]

    # Block floats are sized by the device runtime, which a host-only constructor must not start.
    bfp8_spec = _spec(shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "unsupported data type"):
        ttnn.host_tensor_from_bytes(np.zeros(32 * 32 * 2, dtype=np.uint8), bfp8_spec)


def test_host_tensor_from_bytes_float32_round_trips_through_a_device(device):
    shape = (1, 1, 32, 32)
    expected = torch.randn(shape, dtype=torch.float32)
    raw = expected.contiguous().numpy().view(np.uint8).reshape(-1)

    tensor = ttnn.host_tensor_from_bytes(raw, _spec(shape, dtype=ttnn.float32))

    torch.testing.assert_close(ttnn.to_torch(tensor), expected, rtol=0, atol=0)
    on_device = tensor.to(device)
    torch.testing.assert_close(ttnn.to_torch(on_device.cpu()), expected, rtol=0, atol=0)


def _all_fp8_bytes():
    """Every fp8_e4m3 byte pattern once, as a [1, 1, 8, 32] uint8 tensor: subnormals (0x01-0x07, 0x81-0x87), both
    zeros and both NaNs (0x7F, 0xFF) included. from_torch cannot make these from float32 values: its conversion
    flushes subnormals to zero and writes every NaN as 0x7F."""
    return torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(1, 1, 8, 32)


def _host_bytes(tensor):
    """A single-device host tensor's storage bytes, read through DLPack without any value conversion."""
    return torch.from_dlpack(tensor.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(torch.uint8).flatten()


def test_host_tensor_from_bytes_keeps_every_fp8_e4m3_byte():
    expected = _all_fp8_bytes()
    raw = expected.numpy().reshape(-1)

    tensor = ttnn.host_tensor_from_bytes(raw, _spec(expected.shape, dtype=ttnn.fp8_e4m3))

    assert tensor.dtype == ttnn.fp8_e4m3 and tensor.layout == ttnn.ROW_MAJOR_LAYOUT
    assert list(tensor.shape) == list(expected.shape)
    assert torch.equal(_host_bytes(tensor), expected.flatten())
    view = np.from_dlpack(tensor.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
    assert view.ctypes.data == raw.ctypes.data, "the tensor borrows the buffer rather than copying it"


def test_host_tensor_from_bytes_fp8_e4m3_round_trips_through_a_device(device):
    """All 256 fp8_e4m3 byte patterns reach the device and come back unchanged."""
    expected = _all_fp8_bytes()
    tensor = ttnn.host_tensor_from_bytes(expected.numpy().reshape(-1), _spec(expected.shape, dtype=ttnn.fp8_e4m3))

    on_device = tensor.to(device)
    assert on_device.dtype == ttnn.fp8_e4m3

    assert torch.equal(_host_bytes(on_device.cpu()), expected.flatten())
