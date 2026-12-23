// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "reduce_scatter_minimal_async_op_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <optional>
#include <vector>

namespace ttnn::experimental::prim {

// One ProgramSpec per mesh coordinate (line index, neighbours and fabric muxes are per device).
struct LineReduceScatterProgramFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const ReduceScatterMinimalAsyncParams& operation_attributes,
        const ReduceScatterMinimalAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Rebinds the tensors and the caller's GlobalSemaphores, which are not in the program-cache key, and the row counts
    // of a program that serves any number of rows.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ReduceScatterMinimalAsyncParams& operation_attributes,
        const ReduceScatterMinimalAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

// The line reduce-scatter program of one device. The run args reference the semaphores, which must outlive them.
// `barrier_semaphore` is null when the op needs no startup barrier.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_line_reduce_scatter_program(
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const Tensor& output_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    const GlobalSemaphore& out_ready_semaphore,
    const GlobalSemaphore* barrier_semaphore,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config);

}  // namespace ttnn::experimental::prim
