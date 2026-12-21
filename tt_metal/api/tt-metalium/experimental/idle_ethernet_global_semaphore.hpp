// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::experimental {

/**
 * @brief Allocates a global semaphore on idle Ethernet cores of the given local devices, in the idle Ethernet L1
 * that sockets on those cores also use. Slow dispatch only.
 *
 * @param device Mesh device to create the semaphore on.
 * @param devices Devices of the mesh holding the semaphore; this rank must drive each.
 * @param cores Logical idle Ethernet cores using the semaphore on each of those devices, from
 * experimental::Device::get_available_idle_ethernet_cores.
 * @param initial_value Initial value of the semaphore.
 */
GlobalSemaphore CreateIdleEthernetGlobalSemaphore(
    distributed::MeshDevice& device,
    const distributed::MeshCoordinateRange& devices,
    const CoreRangeSet& cores,
    uint32_t initial_value);

}  // namespace tt::tt_metal::experimental
