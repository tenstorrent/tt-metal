// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/specification/tensor_parameter.hpp>

#include "generalized_moe_gate_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::deepseek::moe::generalized_moe_gate {

// Tensor parameters backing the tensor-backed dataflow buffers. create_program_artifacts and
// override_runtime_arguments both use these names.
inline const tt::tt_metal::TensorParamName kInputTensor{"input_tensor"};
inline const tt::tt_metal::TensorParamName kBiasTensor{"bias_tensor"};
inline const tt::tt_metal::TensorParamName kOutputTensor{"output_tensor"};
inline const tt::tt_metal::TensorParamName kInputIndicesTensor{"input_indices_tensor"};
inline const tt::tt_metal::TensorParamName kOutputIndicesTensor{"output_indices_tensor"};

// Build the program spec and its run args from the current tensors / scalars. Called by create_program_artifacts
// (cache miss) only; the program-cache key is the framework's default hash over the op attributes + tensor_args.
ttnn::device_operation::ProgramArtifacts build_moe_gate_program_artifacts(
    const tensor_args_t& tensor_args, const operation_attributes_t& operation_attrs);

}  // namespace ttnn::operations::experimental::deepseek::moe::generalized_moe_gate
