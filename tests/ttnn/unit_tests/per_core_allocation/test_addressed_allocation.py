# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""L1 and DRAM tensors at caller-given addresses. Only per-core L1 needs the HYBRID allocator."""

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


def test_refused_address_closes_its_graph_scope(device, expect_error):
    spec = _spec(per_core=False)
    held = ttnn.allocate_tensor_on_device(spec, device)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        with expect_error(RuntimeError, r"Held by: buffer \d+"):
            ttnn.experimental_allocate_tensor_on_device_at_address(spec, device, held.buffer_address())
    finally:
        graph = ttnn.graph.end_graph_capture()
    (end,) = [node["params"] for node in graph if node["node_type"] == "function_end"]
    assert end["name"] == "tt::tt_metal::create_device_tensor"
    assert end["aborted"] == "true"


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
