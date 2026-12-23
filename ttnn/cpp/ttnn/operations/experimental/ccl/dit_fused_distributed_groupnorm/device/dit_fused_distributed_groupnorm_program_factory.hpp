// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operation.hpp"
#include "dit_fused_distributed_groupnorm_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// One program per range at ring_size == 1; one per coordinate otherwise. A cache hit rebinds the tensors and the
// caller's GlobalSemaphore; every other value is in the program hash.
struct DitFusedDistributedGroupnormMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const DitFusedDistributedGroupnormParams& operation_attributes,
        const DitFusedDistributedGroupnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::experimental::prim
