// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "deepseek_moe_fast_reduce_nc_fused_device_operation_types.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// Mesh-workload spec factory: builds one ProgramSpec per mesh coordinate (the per-coord reader runtime args
// embed the (row, col) mesh coordinate, so a single replicated spec would not be correct).
struct DeepseekMoEFastReduceNCFusedMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const DeepseekMoEFastReduceNCFusedParams& operation_attributes,
        const DeepseekMoEFastReduceNCFusedInputs& tensor_args,
        std::vector<ttnn::Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::experimental::prim
