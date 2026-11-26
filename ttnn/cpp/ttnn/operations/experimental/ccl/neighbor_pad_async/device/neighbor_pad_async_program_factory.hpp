// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "neighbor_pad_async_device_operation_types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// Returns true when one program serves every size of the padded dims. That
// needs runtime_shapes, a padded dim other than 0 and an interleaved output.
// The fabric cores then split the dims before the padded one, which the program
// hash keeps, rather than the sticks of a padded dim 0.
bool neighbor_pad_async_is_shape_free(const NeighborPadAsyncParams& args, const NeighborPadAsyncInputs& tensor_args);

// One program per coordinate: the fabric neighbours differ per device.
struct NeighborPadAsyncMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const NeighborPadAsyncParams& operation_attributes,
        const NeighborPadAsyncInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // The caller's GlobalSemaphores are not part of the program hash: every cache hit rebinds them and the tensors.
    // A shape-free hit also rewrites the run args that follow the sizes of the padded dims.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const NeighborPadAsyncParams& operation_attributes,
        const NeighborPadAsyncInputs& tensor_args,
        Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
