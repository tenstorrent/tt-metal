// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include <tt-metalium/vocabulary/device_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshCommandQueue;
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::program_cache::detail {
struct CachedProgramFactory;
}  // namespace tt::tt_metal::program_cache::detail

// Internal MeshDevice accessors. Not part of the public API; no stability guarantee.
namespace tt::tt_metal::internal {

// Returns the IDevice at `coord`, or nullptr if `coord` is outside the mesh. Throws if the device is remote.
IDevice* get_device(const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord);

// Returns the IDevice with physical id `physical_device_id`. Throws if it is not in the mesh or is remote.
IDevice* get_device(const distributed::MeshDevice& mesh_device, ChipId physical_device_id);

// Holds `workload`, just enqueued to `mesh_cq` but not in the program cache (for example because the cache is
// disabled), until the device has finished it: the host must keep everything its program factory allocated for it
// (GlobalSemaphores, buffers, op-owned tensors, kernel binaries) until then. It is released by the first
// release_completed_workloads for `mesh_cq` after the device has finished it; every finish() of `mesh_cq` calls that.
void hold_until_complete(
    distributed::MeshDevice& mesh_device,
    distributed::MeshCommandQueue& mesh_cq,
    program_cache::detail::CachedProgramFactory&& workload);

// Releases the workloads held for `mesh_cq` that the device has finished. Does not wait.
void release_completed_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

// The number of workloads held for `mesh_cq`.
std::size_t num_held_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

}  // namespace tt::tt_metal::internal
