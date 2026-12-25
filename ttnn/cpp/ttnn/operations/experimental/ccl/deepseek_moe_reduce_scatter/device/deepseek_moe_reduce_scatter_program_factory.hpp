// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "deepseek_moe_reduce_scatter_device_operation_types.hpp"

#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <vector>

namespace ttnn::experimental::prim {

struct DeepseekMoEReduceScatterMeshWorkloadFactory {
    // One ProgramSpec per coordinate (the ring index is a compile-time arg). The two GlobalSemaphores are parked on
    // MeshWorkloadArtifacts::global_semaphores: [0] in-op synchronization, [1] pre-op barrier.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const DeepseekMoEReduceScatterParams& operation_attributes,
        const DeepseekMoEReduceScatterInputs& tensor_args,
        std::vector<ttnn::Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Binds every tensor by name: input slices may alias, which the pointer-matched default refresh cannot tell apart.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const DeepseekMoEReduceScatterParams& operation_attributes,
        const DeepseekMoEReduceScatterInputs& tensor_args,
        std::vector<ttnn::Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
