// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "ttnn/types.hpp"

namespace ttnn::global_semaphore {

// MeshDevice Creation API
GlobalSemaphore create_global_semaphore(
    MeshDevice* mesh_device,
    const CoreRangeSet& cores,
    uint32_t initial_value,
    BufferType buffer_type = BufferType::L1);

// A global semaphore whose L1 is reserved only on `cores` when the allocator is in hybrid mode, and only on
// `device_coord` when one is given. Without the hybrid allocator it is the lockstep semaphore of
// create_global_semaphore. See tt-metalium/experimental/per_core_allocation/global_semaphore.hpp.
GlobalSemaphore create_per_core_global_semaphore(
    MeshDevice* mesh_device,
    const CoreRangeSet& cores,
    uint32_t initial_value,
    const std::optional<tt::tt_metal::distributed::MeshCoordinate>& device_coord = std::nullopt);

tt::tt_metal::DeviceAddr get_global_semaphore_address(const GlobalSemaphore& global_semaphore);

void reset_global_semaphore_value(const GlobalSemaphore& global_semaphore, uint32_t reset_value);

}  // namespace ttnn::global_semaphore
