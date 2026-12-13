// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <tt-metalium/mesh_trace_id.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/tensor/spec/tensor_spec.hpp>
#include <tt_stl/span.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental::inspector {

// Inspector feature flag
bool IsEnabled();

// Whether tensor spec capture is enabled on op dispatch (checks rtoptions).
bool ShouldCaptureTensorSpecs();

// Returns the current mesh trace id for `mesh_device` if fast dispatch is enabled; otherwise nullopt.
// Fetching the trace id is only supported on fast dispatch and would throw on slow dispatch.
std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshDevice* mesh_device);

// Emit a debug entry for a mesh workload execution, capturing the operation name and tensor specs.
void EmitMeshWorkloadDebugEntry(
    tt::tt_metal::distributed::MeshWorkload& workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    std::vector<TensorSpec> tensor_specs,
    std::optional<tt::tt_metal::distributed::MeshTraceId> trace_id = std::nullopt);

// The same with the tensor specs by pointer (no copies made by the caller): the Inspector interns them, so a spec is
// copied only the first time it is seen. The operation name must outlive the entry (a type name: static storage).
void EmitMeshWorkloadDebugEntry(
    tt::tt_metal::distributed::MeshWorkload& workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    ttsl::Span<const TensorSpec* const> tensor_specs,
    std::optional<tt::tt_metal::distributed::MeshTraceId> trace_id = std::nullopt);

// Drops the per-trace runtime-entry bucket. Called at trace release time.
void ReleaseTraceDebugEntries(tt::tt_metal::distributed::MeshTraceId trace_id);

}  // namespace tt::tt_metal::experimental::inspector
