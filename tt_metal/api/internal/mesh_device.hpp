// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>

#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/vocabulary/device_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {
class IDevice;
class MetalEnv;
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
// actually enqueued may be held: one that was only prepared, or recorded into a command list, never finishes on
// `mesh_cq`.
//
// Completion tracking: on fast dispatch, a host-notify completion event on the workload's sub-device is recorded right
// before `mesh_cq` next enqueues an InFlight workload on that sub-device (whose binary upload already syncs on all
// prior workers of that sub-device, so committed workloads do not add a dispatcher stall). On slow dispatch,
// completion is tracked from observed core idleness rather than EventQuery. Completed owners are detached before the
// next uncached workload is created via release_completed_workloads() and destroyed after releasing the API lock. A
// finish() of `mesh_cq` covering the sub-device releases them too, as do a sub-device manager switch and a quiesce,
// which wait first. On a mesh that spans hosts (which allocate in lockstep), finish() and lifecycle drains release
// after a cross-host barrier, and release_completed_workloads() periodically coordinates per-sub-device completion
// watermarks via a fixed-size all_reduce(MIN) outside the API lock (polling cadence, not a hard cap) so all hosts
// release completed workloads in lockstep without head-of-line blocking across sub-devices. Because cross-host
// reclamation tracks per-queue uncached dispatches and sequence watermarks, active ranks must invoke
// hold_until_complete() collectively in lockstep alongside uncached dispatches and release_completed_workloads().
void hold_until_complete(
    distributed::MeshDevice& mesh_device,
    distributed::MeshCommandQueue& mesh_cq,
    distributed::MeshWorkload& workload,
    program_cache::detail::CachedProgramFactory&& owner);

// Called before creating a new uncached workload that will be dispatched to `mesh_cq` (when the program cache is
// disabled; never on cache hits, prepare(), run(), command-list recording, or NO_DISPATCH graph capture). Reclaims
// completed held workloads without waiting for the device, destroying detached owners outside the API lock. On a mesh
// that spans hosts, periodically coordinates per-sub-device completion watermarks across active ranks via a collective
// outside the API lock, so active ranks must invoke uncached dispatches collectively.
void release_completed_workloads(distributed::MeshDevice& mesh_device, distributed::MeshCommandQueue& mesh_cq);

// The number of workloads held for `mesh_cq`.
std::size_t num_held_workloads(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq);

// TEMPORARY (PR #69935, tt-metal#63377; tracked in .github/deprecations.json as
// open-mesh-device-options-dispatch-core-config):
// Resolves board-default dispatch core type/axis for `env` (ETH on N300/T3K/N300_2x2 when fabric tensix is DISABLED,
// WORKER otherwise). TTNN's open_mesh_device(env=...) calls this so leaving both preferences unset still gets board
// defaults while OpenMeshDeviceOptions keeps the deprecated dispatch_core_config fallback. Delete this helper and pass
// dispatch_core_type / dispatch_core_axis directly once dispatch_core_config is removed (no earlier than four weeks
// after PR #69935 merges).
DispatchCoreConfig resolve_board_dispatch_core_config(
    MetalEnv& env,
    std::optional<DispatchCoreType> requested_type = std::nullopt,
    std::optional<DispatchCoreAxis> requested_axis = std::nullopt);

}  // namespace tt::tt_metal::internal
