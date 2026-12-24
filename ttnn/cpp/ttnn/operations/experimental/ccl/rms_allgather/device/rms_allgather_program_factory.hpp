// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "rms_allgather_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

struct RMSAllGatherProgramFactory {
    // One ProgramSpec per coordinate: device index and fabric neighbors depend on the coordinate.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const RMSAllGatherParams& operation_attributes,
        const RMSAllGatherInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Rebinds every tensor by role and the caller's GlobalSemaphore, which RMSAllGatherDeviceOperation::
    // compute_program_hash excludes from the key. Bindings resolved on the miss are not enough: tensor arguments may
    // share a buffer there (a residual aliasing the input) and not on the hit.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const RMSAllGatherParams& operation_attributes,
        const RMSAllGatherInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
