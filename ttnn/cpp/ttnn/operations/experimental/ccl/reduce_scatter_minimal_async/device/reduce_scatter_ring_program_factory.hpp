// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "reduce_scatter_minimal_async_op_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt_stl/span.hpp>

#include <optional>
#include <vector>

namespace ttnn::experimental::prim {

// One ProgramSpec per mesh coordinate (ring index, neighbours and fabric connections are per device).
struct RingReduceScatterProgramFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const ReduceScatterMinimalAsyncParams& operation_attributes,
        const ReduceScatterMinimalAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Rebinds the tensors and the caller's GlobalSemaphores, which are not in the program-cache key.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ReduceScatterMinimalAsyncParams& operation_attributes,
        const ReduceScatterMinimalAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

// The ring reduce-scatter program of one device. The run args reference the semaphores, which must outlive them.
// `penult_intermediate_tensor` is null unless the intermediate is chunk-paged, `barrier_semaphore` when the op needs
// no startup barrier.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_ring_reduce_scatter_program(
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const Tensor* penult_intermediate_tensor,
    const Tensor& output_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttsl::Span<const GlobalSemaphore> semaphores,
    const GlobalSemaphore* barrier_semaphore,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config);

// ProgramDescriptor form of the ring reduce-scatter, for matmul_reduce_scatter_async only.
ReduceScatterDescriptorArtifacts build_ring_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config);

void apply_ring_reduce_scatter_semaphore_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore);

}  // namespace ttnn::experimental::prim
