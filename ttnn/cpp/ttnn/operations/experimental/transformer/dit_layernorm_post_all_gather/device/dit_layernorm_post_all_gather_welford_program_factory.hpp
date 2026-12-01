// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dit_layernorm_post_all_gather_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

struct PostAllGatherWelfordProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const DitLayernormPostAllGatherParams& operation_attributes,
        const DitLayernormPostAllGatherInputs& tensor_args,
        Tensor& output);
};

}  // namespace ttnn::experimental::prim
