// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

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

// Holds `owner`, which owns `workload`, just enqueued to `mesh_cq` with dispatch sequence `dispatch_seq` (from
// on_workload_dispatched) but not in the program cache (for example because the cache is disabled), until the device
// has finished `workload`: the host must keep everything its program factory allocated for it (GlobalSemaphores,
// buffers, op-owned tensors, kernel binaries) until then. Only a workload that was actually enqueued may be held: one
// that was only prepared, or recorded into a command list, never finishes on `mesh_cq`.
//
// Completion tracking: on fast dispatch, a host-notify completion event on the workload's sub-device is recorded right
// before `mesh_cq` next enqueues an InFlight workload on that sub-device (whose binary upload already syncs on all
// prior workers of that sub-device, so committed workloads do not add a dispatcher stall). On slow dispatch,
// completion is tracked from observed core idleness rather than EventQuery. Completed owners are detached on
// subsequent dispatches via on_workload_dispatched() and destroyed after releasing the API lock. A finish() of
// `mesh_cq` covering the sub-device releases them too, as do a sub-device manager switch and a quiesce, which wait
// first. On a mesh that spans hosts (which allocate in lockstep), finish() and lifecycle drains release after a
// cross-host barrier, and on_workload_dispatched() periodically runs a single-uint64 all_reduce(MIN) watermark
// collective (polling cadence, not a hard cap) so all hosts release completed workloads in lockstep.
void hold_until_complete(
    distributed::MeshDevice& mesh_device,
    distributed::MeshCommandQueue& mesh_cq,
    distributed::MeshWorkload& workload,
    std::uint64_t dispatch_seq,
    program_cache::detail::CachedProgramFactory&& owner);

// Called immediately after a TTNN workload is actually enqueued to `mesh_cq` (cache hit or miss; never for prepare(),
// command-list recording, or NO_DISPATCH graph capture). Returns the queue's monotonic dispatch sequence for this
// submission and reclaims completed held workloads without waiting for the device. On a mesh that spans hosts,
// periodically coordinates a completion watermark across active ranks via a collective, so active ranks must invoke
// dispatches collectively.
std::uint64_t on_workload_dispatched(distributed::MeshDevice& mesh_device, distributed::MeshCommandQueue& mesh_cq);

// The number of workloads held for `mesh_cq`.
std::size_t num_held_workloads(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

}  // namespace tt::tt_metal::internal
