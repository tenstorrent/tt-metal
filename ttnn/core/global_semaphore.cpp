// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/global_semaphore.hpp"

#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/per_core_allocation/global_semaphore.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/core.hpp"

namespace ttnn::global_semaphore {

GlobalSemaphore create_global_semaphore(
    MeshDevice* mesh_device, const CoreRangeSet& cores, uint32_t initial_value, BufferType buffer_type) {
    auto guard = tt::tt_metal::make_allocation_context_guard("ttnn.create_global_semaphore");
    return GlobalSemaphore(
        ttnn::core::current_mesh_command_queue(*mesh_device),
        cores,
        initial_value,
        buffer_type);
}

GlobalSemaphore create_per_core_global_semaphore(
    MeshDevice* mesh_device,
    const CoreRangeSet& cores,
    uint32_t initial_value,
    const std::optional<tt::tt_metal::distributed::MeshCoordinate>& device_coord) {
    auto guard = tt::tt_metal::make_allocation_context_guard("ttnn.create_per_core_global_semaphore");
    return tt::tt_metal::experimental::per_core_allocation::CreatePerCoreGlobalSemaphore(
        ttnn::core::current_mesh_command_queue(*mesh_device), cores, initial_value, device_coord);
}

tt::tt_metal::DeviceAddr get_global_semaphore_address(const GlobalSemaphore& global_semaphore) {
    return global_semaphore.address();
}

void reset_global_semaphore_value(const GlobalSemaphore& global_semaphore, uint32_t reset_value) {
    auto* mesh_device = dynamic_cast<tt::tt_metal::distributed::MeshDevice*>(global_semaphore.device());
    TT_FATAL(mesh_device != nullptr, "Global semaphore does not belong to a MeshDevice");
    global_semaphore.reset_semaphore_value(
        reset_value, ttnn::core::current_mesh_command_queue(*mesh_device));
}

}  // namespace ttnn::global_semaphore
