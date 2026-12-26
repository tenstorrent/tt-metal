// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

// Experimental and subject to change: this header carries no API-stability guarantee.

namespace tt::tt_metal::experimental::addressed_allocation {

// One allocated DRAM range of a device. The DRAM allocator keeps one range for all of a device's banks, so the
// allocation takes [start, end) on every DRAM bank, whichever banks its pages are on.
struct DramAllocation {
    DeviceAddr start = 0;
    DeviceAddr end = 0;
    // The MeshDevice whose allocator holds it, by MeshDevice::id(); none for the device's own allocator, which holds
    // the Buffers made on the device itself.
    std::optional<int> mesh_id;
    // Buffer::unique_id() of the buffer holding it, which is a MeshBuffer's unique_id(). None for a range held without
    // a buffer, as experimental::synchronize_allocator_state leaves the ranges it restores.
    std::optional<uint64_t> buffer_id;
};

// The allocated DRAM ranges of one device of the mesh, sorted by start, one per allocation: those of the device's own
// allocator and of the allocator of every MeshDevice spanning it (the root mesh and its submeshes). Each of these
// allocators keeps its DRAM apart, and first fit in one does not avoid the others' ranges.
std::vector<DramAllocation> get_dram_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord);

}  // namespace tt::tt_metal::experimental::addressed_allocation
