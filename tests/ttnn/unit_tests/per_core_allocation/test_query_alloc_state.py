# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ttnn.experimental_get_l1_occupied_ranges and L1 allocation recording under the HYBRID allocator."""

import torch
import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch
from conftest import requires_hybrid_allocator


def _single_core_tensor(device, core, shard_bytes, per_core):
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), [1, shard_bytes], ttnn.ShardOrientation.ROW_MAJOR
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    if per_core:
        mem_config.experimental_set_per_core_allocation(True)
    data = torch.zeros(1, shard_bytes, dtype=torch.uint8)
    return ttnn.from_torch(
        data, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
    )


def _covers(ranges, begin, end):
    return any(start <= begin and end <= stop for start, stop in ranges)


def _overlaps(ranges, begin, end):
    return any(start < end and begin < stop for start, stop in ranges)


@requires_hybrid_allocator
def test_occupied_ranges_track_per_core_tensor(device):
    core = ttnn.CoreCoord(0, 0)
    other = ttnn.CoreCoord(1, 0)
    shard_bytes = 1024
    tensor = _single_core_tensor(device, core, shard_bytes, per_core=True)
    (coord,) = tensor.device_coords()
    addr = tensor.experimental_per_core_buffer_address(coord, core)

    ranges = ttnn.experimental_get_l1_occupied_ranges(device, coord, core)
    assert all(isinstance(r, tuple) and len(r) == 2 for r in ranges)
    assert _covers(ranges, addr, addr + shard_bytes)
    assert not _overlaps(ttnn.experimental_get_l1_occupied_ranges(device, coord, other), addr, addr + shard_bytes)

    ttnn.deallocate(tensor)
    assert not _overlaps(ttnn.experimental_get_l1_occupied_ranges(device, coord, core), addr, addr + shard_bytes)


@requires_hybrid_allocator
def test_occupied_ranges_track_lockstep_tensor_on_every_core(device):
    core = ttnn.CoreCoord(0, 0)
    shard_bytes = 1024
    tensor = _single_core_tensor(device, core, shard_bytes, per_core=False)
    (coord,) = tensor.device_coords()
    addr = tensor.buffer_address()

    by_core = ttnn.experimental_get_l1_occupied_ranges(device, coord)
    assert by_core
    for ranges in by_core.values():
        assert _covers(ranges, addr, addr + shard_bytes)

    ttnn.deallocate(tensor)


@requires_hybrid_allocator
def test_whole_device_matches_per_core_query(device):
    core = ttnn.CoreCoord(0, 0)
    tensor = _single_core_tensor(device, core, 1024, per_core=True)
    (coord,) = tensor.device_coords()

    by_core = ttnn.experimental_get_l1_occupied_ranges(device, coord)
    assert core in by_core
    for c, ranges in by_core.items():
        assert ranges == ttnn.experimental_get_l1_occupied_ranges(device, coord, c)

    ttnn.deallocate(tensor)


@requires_hybrid_allocator
@skip_for_slow_dispatch()
def test_occupied_ranges_reject_sub_device_manager(device, expect_error):
    core = ttnn.CoreCoord(0, 0)
    coord = ttnn.MeshCoordinate(0, 0)
    manager = device.create_sub_device_manager(
        [ttnn.SubDevice([ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])])], 4096
    )
    device.load_sub_device_manager(manager)
    try:
        with expect_error(RuntimeError, "does not support a loaded sub-device manager"):
            ttnn.experimental_get_l1_occupied_ranges(device, coord, core)
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)
    assert ttnn.experimental_get_l1_occupied_ranges(device, coord, core) is not None


def _events_at(events, kind, address, core):
    return [e for e in events if e.kind == kind and e.address == address and e.core == core]


def _assert_allocated_then_freed(events, address, core, placement, size):
    (allocation,) = _events_at(events, ttnn.L1AllocationEventKind.ALLOCATE, address, core)
    (deallocation,) = _events_at(events, ttnn.L1AllocationEventKind.DEALLOCATE, address, core)
    assert allocation.sequence < deallocation.sequence
    for event in (allocation, deallocation):
        assert event.placement == placement
        assert event.buffer_type == ttnn.BufferType.L1
        assert event.size == size
    assert allocation.allocator_id == deallocation.allocator_id
    assert allocation.bottom_up is not None
    assert deallocation.bottom_up is None


@requires_hybrid_allocator
def test_l1_allocation_recording_pairs_allocations_and_frees(device):
    core = ttnn.CoreCoord(0, 0)
    shard_bytes = 1024
    ttnn.experimental_start_l1_allocation_recording()
    try:
        per_core = _single_core_tensor(device, core, shard_bytes, per_core=True)
        lockstep = _single_core_tensor(device, core, shard_bytes, per_core=False)
        (coord,) = per_core.device_coords()
        per_core_addr = per_core.experimental_per_core_buffer_address(coord, core)
        lockstep_addr = lockstep.buffer_address()
        ttnn.deallocate(per_core)
        ttnn.deallocate(lockstep)
    finally:
        ttnn.experimental_stop_l1_allocation_recording()

    events = ttnn.experimental_get_l1_allocation_events(device, coord)
    assert all(e.device_coord == coord for e in events)
    _assert_allocated_then_freed(events, per_core_addr, core, ttnn.L1AllocationPlacement.PER_CORE, shard_bytes)
    _assert_allocated_then_freed(events, lockstep_addr, None, ttnn.L1AllocationPlacement.LOCKSTEP, shard_bytes)


@requires_hybrid_allocator
def test_l1_allocation_recording_captures_transient_allocation(device):
    core = ttnn.CoreCoord(0, 0)
    shard_bytes = 1024

    def allocate_and_free():
        tensor = _single_core_tensor(device, core, shard_bytes, per_core=True)
        (coord,) = tensor.device_coords()
        return coord, tensor.experimental_per_core_buffer_address(coord, core)

    ttnn.experimental_start_l1_allocation_recording()
    try:
        coord, addr = allocate_and_free()
    finally:
        ttnn.experimental_stop_l1_allocation_recording()

    events = ttnn.experimental_get_l1_allocation_events(device, coord)
    _assert_allocated_then_freed(events, addr, core, ttnn.L1AllocationPlacement.PER_CORE, shard_bytes)


@requires_hybrid_allocator
def test_l1_allocation_recording_off_records_nothing(device):
    core = ttnn.CoreCoord(0, 0)
    coord = ttnn.MeshCoordinate(0, 0)
    ttnn.experimental_start_l1_allocation_recording()
    ttnn.experimental_stop_l1_allocation_recording()

    tensor = _single_core_tensor(device, core, 1024, per_core=True)
    ttnn.deallocate(tensor)
    assert ttnn.experimental_get_l1_allocation_events(device, coord) == []
