// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/addressed_allocation/allocator_state.hpp>

#include <algorithm>
#include <limits>

#include "impl/addressed_allocation/spanning_meshes.hpp"
#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal::experimental::addressed_allocation {

std::vector<DramAllocation> get_dram_allocations(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    const AllocatorsOverChip over = allocators_over_chip(mesh_device, device_coord, "get_dram_allocations");
    std::vector<DramAllocation> found;
    for (size_t index = 0; index < over.allocators.size(); index++) {
        // The chip's own allocator comes first, then the meshes' in order.
        const std::optional<int> mesh_id = index == 0 ? std::nullopt : std::optional<int>(over.meshes[index - 1]->id());
        for (const auto& occupant :
             over.allocators[index]->get_dram_occupants(0, std::numeric_limits<DeviceAddr>::max())) {
            found.push_back(
                {.start = occupant.begin, .end = occupant.end, .mesh_id = mesh_id, .buffer_id = occupant.buffer_id});
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const DramAllocation& lhs, const DramAllocation& rhs) {
        return lhs.start < rhs.start;
    });
    return found;
}

}  // namespace tt::tt_metal::experimental::addressed_allocation
