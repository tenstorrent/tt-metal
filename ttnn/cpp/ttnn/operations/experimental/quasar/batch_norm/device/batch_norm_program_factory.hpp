// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "batch_norm_device_operation_types.hpp"

namespace ttnn::prim::qsr {

// Interleaved inference batch_norm (Metal 2.0 / MetalV2FactoryConcept). The unit of work is one tile: every
// tile goes to exactly one compute unit of one node, and the thread plan of a node follows from the tiles it
// gets (see the factory's work split).
struct BatchNormProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const BatchNormParams& operation_attributes, const BatchNormInputs& tensor_args, Tensor& tensor_return_value);
};

}  // namespace ttnn::prim::qsr
