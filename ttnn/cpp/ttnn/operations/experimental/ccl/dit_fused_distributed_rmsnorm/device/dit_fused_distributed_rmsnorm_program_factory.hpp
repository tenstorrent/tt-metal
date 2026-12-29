// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operation.hpp"
#include "dit_fused_distributed_rmsnorm_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// One program per range. On the all-gather path the chips differ in the forwarder's ring index, fabric routes and
// fabric connections, which are per-device run args; where those are not supported, each chip has its own program.
struct DitFusedDistributedRmsnormMeshWorkloadFactory {
    struct shared_variables_t {};
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const DitFusedDistributedRmsnormParams& operation_attributes,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const DitFusedDistributedRmsnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value);

    // Re-applies what DitFusedDistributedRmsnormDeviceOperation::compute_program_hash excludes from the key (the live
    // tile-row count and the caller's GlobalSemaphore) and every tensor by name (two tensor arguments may share a
    // buffer, e.g. weight and bias, or rope_cos and rope_sin). The per-device run args keep their values.
    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const DitFusedDistributedRmsnormParams& operation_attributes,
        const DitFusedDistributedRmsnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
