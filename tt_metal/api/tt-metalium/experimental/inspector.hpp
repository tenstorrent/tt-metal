// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

namespace tt::tt_metal {
class MeshTensor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshBuffer;
class MeshCommandQueue;
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental::inspector {

// Inspector feature flag
bool IsEnabled();

// Whether tensor spec capture is enabled on op dispatch (checks rtoptions).
bool ShouldCaptureTensorSpecs();

// Returns the current mesh trace id of `mesh_cq` if fast dispatch is enabled; otherwise nullopt.
// Fetching the trace id is only supported on fast dispatch and would throw on slow dispatch.
std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshCommandQueue& mesh_cq);

// Same as above for command queue `cq_id` of `mesh_device`. The queue is only looked up with fast dispatch, so
// `cq_id` is not validated on slow dispatch.
std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint8_t cq_id);

// A tensor an operation reads or writes.
struct OperationTensor {
    TensorSpec spec;
    bool is_output = false;
    // Its device memory, or null if it has none, like a tensor on the host.
    const tt::tt_metal::distributed::MeshBuffer* mesh_buffer = nullptr;
};

// Emit a debug entry for a mesh workload execution: the operation's name, and its tensors with where each is.
void EmitMeshWorkloadDebugEntry(
    tt::tt_metal::distributed::MeshWorkload& workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    std::vector<OperationTensor> tensors,
    std::optional<tt::tt_metal::distributed::MeshTraceId> trace_id = std::nullopt);

// Drops the per-trace runtime-entry bucket. Called at trace release time.
void ReleaseTraceDebugEntries(tt::tt_metal::distributed::MeshTraceId trace_id);

// Marks `tensor` for tt-triage to dump as `name`, while its memory is allocated or until UntrackTensor is called.
// For a view, which owns no memory, pass the unique id of the allocation it reads as `allocation_id`; without it,
// the view is tracked while its MeshBuffer object exists.
// `device_coords` are the devices of the mesh the tensor is on; empty means all of them.
// Returns false if the Inspector is disabled, or if the tensor cannot be tracked, which logs why. On a host that
// holds none of the tensor's devices, nothing is recorded and true is returned: the hosts that hold them record it.
bool TrackTensor(
    const tt::tt_metal::MeshTensor& tensor,
    std::string_view name,
    std::optional<std::uint64_t> allocation_id = std::nullopt,
    std::span<const tt::tt_metal::distributed::MeshCoordinate> device_coords = {});

// Stops tracking `tensor`. Pass the same `allocation_id` and `device_coords` as to TrackTensor.
void UntrackTensor(
    const tt::tt_metal::MeshTensor& tensor,
    std::optional<std::uint64_t> allocation_id = std::nullopt,
    std::span<const tt::tt_metal::distributed::MeshCoordinate> device_coords = {});

}  // namespace tt::tt_metal::experimental::inspector
