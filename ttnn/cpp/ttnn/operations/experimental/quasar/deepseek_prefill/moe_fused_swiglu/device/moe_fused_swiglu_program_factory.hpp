// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "moe_fused_swiglu_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_fused_swiglu {

struct MoeFusedSwiGluProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const OperationArguments& operation_arguments,
        const TensorArguments& tensor_arguments,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_fused_swiglu
