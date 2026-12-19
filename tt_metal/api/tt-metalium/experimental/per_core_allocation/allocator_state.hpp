// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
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

// What holds an L1 allocation get_l1_allocations reports.
enum class L1AllocationKind {
    // At one address on every bank: the lockstep allocator (0) of the device or of a MeshDevice spanning it.
    Lockstep,
    // On this core alone: the allocator of the core's bank (bank id + 1).
    PerCore,
    // A MeshBuffer's lockstep allocation, mirrored from its MeshDevice's allocator into the device's lockstep
    // allocator so per-core allocations there avoid it.
    MeshBufferMirror,
    // Persistent L1 (e.g. PrefetcherPipe), outside the bank allocators.
    Persistent,
};

// One allocated L1 range of one core.
struct L1Allocation {
    DeviceAddr start = 0;
    DeviceAddr end = 0;
    L1AllocationKind kind = L1AllocationKind::Lockstep;
    // The bank allocator holding it: 0 for Lockstep and MeshBufferMirror, the core's bank id + 1 for PerCore. None
    // for Persistent.
    std::optional<uint32_t> allocator_id;
    // Buffer::unique_id() of the buffer holding it; for a MeshBufferMirror, the MeshBuffer's unique_id(). None for
    // Persistent, and for a Lockstep range held without a buffer (as experimental::synchronize_allocator_state leaves
    // the ranges it restores).
    std::optional<uint64_t> buffer_id;
};

// The allocated L1 ranges on one core of one device, from the allocators get_l1_occupied_ranges reads, sorted by start.
// Each allocation is its own range, apart from persistent L1, whose adjacent ranges are coalesced within each allocator
// (two allocators' persistent L1 stays two ranges). A MeshBuffer's lockstep allocation is reported once, as its
// MeshBufferMirror. Requires AllocatorMode::HYBRID.
std::vector<L1Allocation> get_l1_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord, const CoreCoord& core);

// Same query for every core that owns an L1 bank on the device.
std::unordered_map<CoreCoord, std::vector<L1Allocation>> get_l1_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord);

}  // namespace tt::tt_metal::experimental::per_core_allocation
