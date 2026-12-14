// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_metal::experimental::per_core_allocation {

using AddressRanges = std::vector<std::pair<DeviceAddr, DeviceAddr>>;

// Occupied L1 [start, end) ranges on one core of one device: lockstep, this core's per-core
// allocations and persistent L1, sorted and coalesced. Requires AllocatorMode::HYBRID.
AddressRanges get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord, const CoreCoord& core);

// Same query for every core that owns an L1 bank on the device.
std::unordered_map<CoreCoord, AddressRanges> get_l1_occupied_ranges(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord);

enum class L1AllocationEventKind : uint8_t {
    ALLOCATE,
    DEALLOCATE,
    // The allocator released every block of this buffer type and placement at once (deallocate_buffers, clear, or an
    // allocator state override); LOCKSTEP also covers RANGE_LOCKSTEP. Such an event has no core, and its address and
    // size are 0.
    DEALLOCATE_ALL,
};

// Where an allocation's address holds.
enum class L1AllocationPlacement : uint8_t {
    LOCKSTEP,  // On every L1 bank of the device: lockstep L1 and L1_SMALL.
    // Reserved in the lockstep allocator on every bank, but kept clear of PER_CORE blocks only on the buffer's own
    // cores, so on other cores it can overlap them (experimental/range_lockstep_allocation).
    RANGE_LOCKSTEP,
    PER_CORE,    // On one core, which picked the address independently (AllocatorMode::HYBRID).
    PERSISTENT,  // On one core of a persistent L1 arena allocation, which holds the same address on all of its cores.
};

struct L1AllocationEvent {
    // Order of the event among every event recorded in the process since recording started, starting at 0.
    uint64_t sequence = 0;
    // The allocator that made it, unique within the process. A device and each MeshDevice have one.
    uint64_t allocator_id = 0;
    // True when a MeshDevice's allocator made it. Such an event is returned for every device the mesh spans, with the
    // same sequence number.
    bool from_mesh_allocator = false;
    distributed::MeshCoordinate device_coord;
    // Set for PER_CORE and PERSISTENT allocations and deallocations.
    std::optional<CoreCoord> core;
    DeviceAddr address = 0;
    // Bytes reserved at address on each bank or core the event covers, after the allocator's rounding.
    DeviceAddr size = 0;
    L1AllocationEventKind kind = L1AllocationEventKind::ALLOCATE;
    BufferType buffer_type = BufferType::L1;
    L1AllocationPlacement placement = L1AllocationPlacement::LOCKSTEP;
    // Set for ALLOCATE: whether the allocator placed it from the bottom of the free range rather than the top.
    std::optional<bool> bottom_up;
};

// Records the allocations and deallocations that the L1 and L1_SMALL allocators of every device and MeshDevice in the
// process, and their persistent L1 arenas, make until stop_l1_allocation_recording(), an op's temporary buffers
// included. L1 those allocators do not place is not recorded: a Program's circular buffers, DFBs and scratchpads, the
// kernel config region, and service-core L1. Starting clears the events of an earlier recording and restarts sequence
// numbers at 0.
//
// Allocations that copy another allocator's state are not recorded, because the allocator that placed the buffer
// records it: the mirror of a HYBRID lockstep MeshBuffer in each device allocator, and the state an allocator state
// override installs. So a DEALLOCATE can come without its ALLOCATE: for a block allocated before recording started, and
// for a block an allocator state override installed.
void start_l1_allocation_recording();

// Stops recording. The events recorded so far stay readable until the next start.
void stop_l1_allocation_recording();

// Events recorded on one device, by its own allocator and by the allocator of every MeshDevice spanning it, in
// sequence order. Events of allocators destroyed since they were recorded are not returned, nor events of a sub-device
// manager's allocators. Does not support a loaded sub-device manager.
std::vector<L1AllocationEvent> get_l1_allocation_events(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord);

}  // namespace tt::tt_metal::experimental::per_core_allocation
