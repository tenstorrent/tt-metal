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
class MeshWorkload;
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

// Holds `owner`, which owns `workload`, just enqueued to `mesh_cq` but not in the program cache (for example because
// the cache is disabled), until the device has finished `workload`: the host must keep everything its program factory
// allocated for it (GlobalSemaphores, buffers, op-owned tensors, kernel binaries) until then. Only a workload that was
// enqueued may be held: one that was only prepared, or recorded into a command list, never finishes on `mesh_cq`.
//
// Its completion is recorded on `mesh_cq` right before `mesh_cq` next enqueues a workload on the same sub-device, whose
// go signal already waits for it, so holding never delays work on other sub-devices. It is then released by the first
// release_completed_workloads for `mesh_cq` after it has finished. A finish() of `mesh_cq` that covers its sub-device
// releases it too, as do a sub-device manager switch and a quiesce, which wait for it first. On a mesh that spans
// several hosts, which allocate in lockstep, every host must free it at the same point: there finish(), the
// sub-device manager switch and the quiesce release it after a cross-host barrier, and release_completed_workloads
// releases it only once a bounded number are held and its completion has passed on every host.
void hold_until_complete(
    distributed::MeshDevice& mesh_device,
    distributed::MeshCommandQueue& mesh_cq,
    distributed::MeshWorkload& workload,
    program_cache::detail::CachedProgramFactory&& owner);

// Releases the workloads held for `mesh_cq` whose recorded completion has passed. Does not wait for the device. On a
// mesh that spans several hosts, releases nothing until a bounded number are held, then only those whose completion
// has passed on every host, which the hosts agree on with a collective, so every host must call it at the same point.
void release_completed_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

// The number of workloads held for `mesh_cq`.
std::size_t num_held_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

}  // namespace tt::tt_metal::internal
