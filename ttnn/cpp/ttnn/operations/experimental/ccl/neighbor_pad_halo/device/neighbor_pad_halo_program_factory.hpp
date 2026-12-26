// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "neighbor_pad_halo_device_operation_types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// One program per coordinate: the fabric neighbours differ per device.
struct NpHaloMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const NpHaloParams& operation_attributes,
        const NpHaloInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // The caller's GlobalSemaphores are not part of the program hash: every cache hit rebinds them and the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const NpHaloParams& operation_attributes,
        const NpHaloInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
