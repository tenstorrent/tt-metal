// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/utils/program_cache.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace ttnn::device_operation::detail {

// Workloads enqueued while the program cache is disabled. Each is held, with everything its program factory allocated
// for it (GlobalSemaphores, buffers, op-owned tensors, kernel binaries), until the MeshEvent recorded after its enqueue
// completes: Metal requires the host to keep those allocations until the last program that uses them has finished.

// Holds `workload` until `completion`, a host-notify event recorded on the command queue that ran it, completes.
// Releases `mesh_device`'s completed workloads first, and waits for the oldest one if too many are pending.
void retire_uncached_workload(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::distributed::MeshEvent completion,
    tt::tt_metal::program_cache::detail::CachedProgramFactory&& workload);

// Releases `mesh_device`'s held workloads whose events have completed. Does not wait.
void release_completed_uncached_workloads(tt::tt_metal::distributed::MeshDevice& mesh_device);

// Waits for every workload held for `mesh_device` and releases it.
void drain_uncached_workloads(tt::tt_metal::distributed::MeshDevice& mesh_device);

// The number of workloads held for `mesh_device`.
std::size_t num_pending_uncached_workloads(const tt::tt_metal::distributed::MeshDevice& mesh_device);

}  // namespace ttnn::device_operation::detail
