// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::experimental::per_core_allocation {

// Creates a global semaphore whose L1 is reserved only where it is used.
//
// GlobalSemaphore's own constructors always take a lockstep buffer: with the hybrid allocator
// (TT_METAL_ALLOCATOR_MODE_HYBRID=1) the 4 bytes cost one allocator block on every core of every device, also on
// the cores that never touch the semaphore. This function reserves the block on the cores of `cores` only.
//
// With the hybrid allocator:
//  - Without `device_coord`: L1 is reserved on `cores` of every device of the mesh, at one address that is free on
//    all of them. The mesh must be driven by this process alone; on a mesh shared by several MPI ranks the call
//    fails on every rank.
//  - With `device_coord`: L1 is reserved on `cores` of that one device only, and only that device is written, at
//    creation and by reset_semaphore_value(). No other device holds the semaphore: do not hand its address to a
//    kernel running on another device. On a mesh shared by several MPI ranks every rank must make the call, in the
//    same order: the rank driving the device reserves and writes, and the others learn the address from it. If the
//    reservation or the write of `initial_value` fails on that rank, the call fails on every rank.
//  - The address is shared only between MPI ranks that each drive a device of the mesh. A process that opened the
//    mesh but drives none of its devices, while one other process drives all of them, cannot learn the address:
//    there the call fails, with or without `device_coord`, while it succeeds on the process that drives the devices.
//    Make the call only on the driving process in that setup.
//  - The semaphore owns the reservation. It is freed when the last copy of the GlobalSemaphore is destroyed.
//  - GlobalSemaphore::address() returns the address, which is the same on every core and device it is reserved on.
//  - The call fails, and reserves nothing, when no address is free on all of those cores at once.
//
// Without the hybrid allocator there is no per-core L1, so:
//  - Without `device_coord` this is GlobalSemaphore(mesh_cq, cores, initial_value, BufferType::L1).
//  - With `device_coord` the buffer is the same lockstep buffer, but only that device is written.
//
// `initial_value`, when given, is written through `mesh_cq` with fast dispatch (blocking).
GlobalSemaphore CreatePerCoreGlobalSemaphore(
    distributed::MeshCommandQueue& mesh_cq,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    const std::optional<distributed::MeshCoordinate>& device_coord = std::nullopt);

// Same as above, on `device`, writing through `device.mesh_command_queue(cq_id)`.
GlobalSemaphore CreatePerCoreGlobalSemaphore(
    distributed::MeshDevice& device,
    const CoreRangeSet& cores,
    std::optional<uint32_t> initial_value,
    const std::optional<distributed::MeshCoordinate>& device_coord = std::nullopt,
    uint8_t cq_id = 0);

}  // namespace tt::tt_metal::experimental::per_core_allocation
