// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/ccl/broadcast/device/broadcast_device_operation_types.hpp"

#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

struct BroadcastProgramFactory {
    // Workload-scoped GlobalSemaphores; one ProgramSpec per coord.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const BroadcastParams& operation_attributes,
        const BroadcastInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::prim
