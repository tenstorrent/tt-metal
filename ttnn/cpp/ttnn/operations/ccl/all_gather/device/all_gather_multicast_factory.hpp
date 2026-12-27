// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "all_gather_device_operation_types.hpp"

#include "ttnn/distributed/types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::ccl {

struct AllGatherMulticastFactory {
    // Workload-scoped GlobalSemaphores; one ProgramSpec per coord.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AllGatherParams& operation_attributes,
        const AllGatherInputs& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::ccl
