// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/data_movement/reshape_view/device/reshape_device_operation_types.hpp"

namespace ttnn::prim {

struct ReshapeViewTiledProgramFactory {
    // create_program_artifacts() materializes the host-computed input-to-output
    // page-mapping tensor onto the device and carries the owning MeshTensor in the
    // artifact's op_owned_tensors, so its backing buffer outlives the cached program.
    // The mapping is fully determined by the hashed input/output shapes.
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ReshapeViewParams& operation_attributes,
        const ReshapeViewInputs& tensor_args,
        Tensor& tensor_return_value);

    // The most reader/writer pairs (1 to 3) the program may run: one per output page of the busiest core, and on
    // Quasar no more than fit the L1 that is free for program buffers right now. The L1 limit changes with what
    // lives in L1 while the tensor specs stay the same, so the program hash includes the answer. Other
    // architectures always get 1.
    static uint32_t max_pairs(const ReshapeViewParams& operation_attributes, const Tensor& input);
};

}  // namespace ttnn::prim
