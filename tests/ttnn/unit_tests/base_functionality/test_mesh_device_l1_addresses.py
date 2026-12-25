# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""MeshDevice.lowest_occupied_compute_l1_address: the lowest L1 buffer a program's circular buffers must end below, above
the L1 allocator base (ttnn.get_allocator_base_address)."""

import torch

import ttnn
from conftest import requires_hybrid_allocator


def _l1_tensor(device, width):
    return ttnn.from_torch(
        torch.zeros(1, 1, 32, width),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def test_l1_allocator_base(device):
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    assert base > 0
    t = _l1_tensor(device, 32 * 64)
    assert t.buffer_address() >= base  # every L1 buffer is above the allocator base
    ttnn.deallocate(t)


def test_lowest_occupied_compute_l1_address(device):
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    before = device.lowest_occupied_compute_l1_address()

    a = _l1_tensor(device, 32 * 64)
    low_a = device.lowest_occupied_compute_l1_address()
    assert low_a is not None and base <= low_a <= a.buffer_address()
    assert before is None or low_a <= before

    b = _l1_tensor(device, 32 * 64)
    low_ab = device.lowest_occupied_compute_l1_address()
    assert low_ab <= min(a.buffer_address(), b.buffer_address())

    ttnn.deallocate(b)
    assert device.lowest_occupied_compute_l1_address() == low_a
    ttnn.deallocate(a)
    assert device.lowest_occupied_compute_l1_address() == before


@requires_hybrid_allocator
def test_lowest_occupied_compute_l1_address_includes_per_core_allocation(device):
    core = ttnn.CoreCoord(1, 0)
    shape = (1, 1024)
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), list(shape), ttnn.ShardOrientation.ROW_MAJOR
    )
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    memory_config.experimental_set_per_core_allocation(True)

    before = device.lowest_occupied_compute_l1_address()
    tensor = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, device, memory_config)
    (coord,) = tensor.device_coords()
    address = tensor.experimental_per_core_buffer_address(coord, core)
    assert before is None or address < before
    assert device.lowest_occupied_compute_l1_address() == address

    ttnn.deallocate(tensor)
    assert device.lowest_occupied_compute_l1_address() == before
