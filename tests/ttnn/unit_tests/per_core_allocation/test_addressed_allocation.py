# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""L1 and DRAM tensors and socket buffers at caller-given addresses. L1 needs the HYBRID allocator; DRAM does not."""

import pytest
import torch
import ttnn

from conftest import requires_hybrid_allocator

CORE0 = ttnn.CoreCoord(0, 0)
CORE1 = ttnn.CoreCoord(1, 0)
SHARD_BYTES = 1024


def _spec(per_core):
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(CORE0, CORE1)]), [1, SHARD_BYTES], ttnn.ShardOrientation.ROW_MAJOR
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    if per_core:
        mem_config.experimental_set_per_core_allocation(True)
    data = torch.zeros(2, SHARD_BYTES, dtype=torch.uint8)
    return ttnn.from_torch(data, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mem_config).spec


def _dram_spec(sharded):
    if sharded:
        banks = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
        shard_spec = ttnn.ShardSpec(banks, [1, SHARD_BYTES], ttnn.ShardOrientation.ROW_MAJOR)
        mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)
    else:
        mem_config = ttnn.DRAM_MEMORY_CONFIG
    data = torch.zeros(2, SHARD_BYTES, dtype=torch.uint8)
    return ttnn.from_torch(data, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mem_config).spec


@requires_hybrid_allocator
def test_lockstep_tensor_at_address(device, expect_error):
    spec = _spec(per_core=False)
    probe = ttnn.allocate_tensor_on_device(spec, device)
    address = probe.buffer_address()
    ttnn.deallocate(probe)

    tensor = ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)
    assert tensor.buffer_address() == address
    with expect_error(RuntimeError, rf"Held by: buffer \d+ at \[{address:#x}"):
        ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)

    ttnn.deallocate(tensor)
    again = ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)
    assert again.buffer_address() == address
    ttnn.deallocate(again)


@pytest.mark.parametrize("sharded", [False, True], ids=["dram_interleaved", "dram_sharded"])
def test_dram_tensor_at_address(device, sharded, expect_error):
    spec = _dram_spec(sharded)
    probe = ttnn.allocate_tensor_on_device(spec, device)
    address = probe.buffer_address()
    ttnn.deallocate(probe)

    tensor = ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)
    assert tensor.buffer_address() == address
    with expect_error(RuntimeError, rf"Held by: buffer {tensor.buffer_unique_id()} at \[{address:#x}"):
        ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)

    ttnn.deallocate(tensor)
    again = ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, address)
    assert again.buffer_address() == address
    ttnn.deallocate(again)


@requires_hybrid_allocator
def test_per_core_single_device_tensor_at_addresses(device, expect_error):
    spec = _spec(per_core=True)
    coord = ttnn.MeshCoordinate(0, 0)
    probe = ttnn.experimental_allocate_single_device_tensor(device, coord, spec)
    top = probe.experimental_per_core_buffer_address(coord, CORE0)
    ttnn.deallocate(probe)
    addresses = {CORE0: top, CORE1: top - 2 * SHARD_BYTES}

    tensor = ttnn.experimental_allocate_single_device_tensor(device, coord, spec, per_core_addresses=addresses)
    assert tensor.experimental_per_core_buffer_address(coord, CORE0) == top
    assert tensor.experimental_per_core_buffer_address(coord, CORE1) == top - 2 * SHARD_BYTES
    with expect_error(RuntimeError, "per-core buffer"):
        ttnn.experimental_allocate_single_device_tensor(device, coord, spec, per_core_addresses=addresses)
    ttnn.deallocate(tensor)

    # An empty map asks for no address, which is not first fit.
    with expect_error(RuntimeError, "An empty map gives no core an address"):
        ttnn.experimental_allocate_single_device_tensor(device, coord, spec, per_core_addresses={})


@requires_hybrid_allocator
def test_l1_allocations_name_their_allocator_and_buffer(device):
    coord = ttnn.MeshCoordinate(0, 0)

    def at(core, start):
        return [a for a in ttnn.experimental_get_l1_allocations(device, coord, core) if a.start == start]

    lockstep = ttnn.allocate_tensor_on_device(_spec(per_core=False), device)
    address = lockstep.buffer_address()
    (mirror,) = at(CORE0, address)
    assert mirror.kind == ttnn.ExperimentalL1AllocationKind.MESH_BUFFER_MIRROR
    assert mirror.allocator_id == 0
    assert mirror.buffer_id == lockstep.buffer_unique_id()

    per_core = ttnn.experimental_allocate_single_device_tensor(device, coord, _spec(per_core=True))
    per_core_address = per_core.experimental_per_core_buffer_address(coord, CORE1)
    (entry,) = at(CORE1, per_core_address)
    assert entry.kind == ttnn.ExperimentalL1AllocationKind.PER_CORE
    assert entry.allocator_id > 0
    assert entry.buffer_id == per_core.buffer_unique_id()
    by_core = ttnn.experimental_get_l1_allocations(device, coord)
    assert any(a.start == per_core_address and a.buffer_id == entry.buffer_id for a in by_core[CORE1])

    ttnn.deallocate(lockstep)
    ttnn.deallocate(per_core)
    assert not at(CORE0, address)
    assert not at(CORE1, per_core_address)


def test_dram_allocations_name_their_allocator_and_buffer(device):
    coord = ttnn.MeshCoordinate(0, 0)

    def at(start):
        return [a for a in ttnn.experimental_get_dram_allocations(device, coord) if a.start == start]

    tensor = ttnn.allocate_tensor_on_device(_dram_spec(sharded=False), device)
    address = tensor.buffer_address()
    (entry,) = at(address)
    assert entry.end > address
    assert entry.mesh_id == device.id()
    assert entry.buffer_id == tensor.buffer_unique_id()

    ttnn.deallocate(tensor)
    assert not at(address)


def test_socket_memory_config_addresses():
    mem_config = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, 1024)
    assert mem_config.fifo_address is None
    assert mem_config.sender_config_address is None
    assert mem_config.receiver_config_address is None
    mem_config.fifo_address = 0x20000
    mem_config.sender_config_address = 0x21000
    mem_config.receiver_config_address = 0x22000
    assert (mem_config.fifo_address, mem_config.sender_config_address, mem_config.receiver_config_address) == (
        0x20000,
        0x21000,
        0x22000,
    )
