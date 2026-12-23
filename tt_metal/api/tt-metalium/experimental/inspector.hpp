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

// Whether the Inspector is active for the context `mesh_device` belongs to.
bool IsEnabled(const tt::tt_metal::distributed::MeshDevice& mesh_device);

// Whether tensor spec capture on op dispatch is enabled for the context `mesh_device` belongs to.
bool ShouldCaptureTensorSpecs(const tt::tt_metal::distributed::MeshDevice& mesh_device);

// Returns the current mesh trace id of `mesh_cq` if fast dispatch is enabled; otherwise nullopt.
// Fetching the trace id is only supported on fast dispatch and would throw on slow dispatch.
std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshCommandQueue& mesh_cq);

// Same as above for command queue `cq_id` of `mesh_device`. The queue is only looked up with fast dispatch, so
// `cq_id` is not validated on slow dispatch.
std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint8_t cq_id);

// A tensor an operation reads or writes.
struct OperationTensor {
    // Its id. The Inspector uses the one the tensor was made with instead, found by `key`, if it recorded the tensor.
    std::uint64_t tensor_id{};
    const void* key = nullptr;  // the key TensorCreated recorded it under
    TensorSpec spec;
    bool is_output = false;
    // Its device memory, or null if it has none, like a tensor on the host.
    const tt::tt_metal::distributed::MeshBuffer* mesh_buffer = nullptr;
};

// Emit a debug entry for a mesh workload execution on `mesh_device`: the operation's name, and its tensors with where
// each is.
void EmitMeshWorkloadDebugEntry(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::distributed::MeshWorkload& workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    std::vector<OperationTensor> tensors,
    std::optional<tt::tt_metal::distributed::MeshTraceId> trace_id = std::nullopt);

// What ttnn holds for a recorded tensor now.
struct HeldTensor {
    const tt::tt_metal::MeshTensor* mesh_tensor = nullptr;
    std::span<const tt::tt_metal::distributed::MeshCoordinate> device_coords;  // the devices of its mesh it is on
};

// Looks up the tensor recorded under `key`: what it holds now, or nothing if its memory is not allocated. Called when
// tt-triage asks, while TensorDestroyed(key) waits, so it must not call it or TensorCreated.
using TensorLookup = std::optional<HeldTensor> (*)(const void* key);

// Sets how recorded tensors are looked up. ttnn sets it before it records a tensor.
void SetTensorLookup(TensorLookup lookup);

// Records a device tensor that ttnn created on `mesh_device`, so tt-triage can read it until TensorDestroyed(key).
// `tensor_id` is the id it is made with; a new id it gets later is not recorded. `memory` is the MeshBuffer that owns
// its memory (null if not known): a tensor made in memory that an earlier one was made in, as a reshape is, is recorded
// as a view of that one. Nothing is recorded if the Inspector or its RPC server is off.
void TensorCreated(
    const void* key,
    std::uint64_t tensor_id,
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_metal::distributed::MeshBuffer* memory);

// Drops the tensor recorded under `key`. Once it returns, tt-triage is not reading it, so its memory can be freed.
void TensorDestroyed(const void* key);

}  // namespace tt::tt_metal::experimental::inspector
