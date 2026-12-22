// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "per_token_cast_back_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim::qsr::per_token_cast_back {

// Cache hits: every tensor (input_e4m3, input_scale, output and, on the token-count-aware path, the three
// expert_* metadata tensors) reaches the kernels as a tensor binding, which the framework re-binds on a hit.
// Everything else in the runtime args (core index, H, per-core row split) derives from hashed tensor specs and
// attributes, so no override_runtime_arguments is needed.
struct PerTokenCastBackProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PerTokenCastBackParams& operation_attributes,
        const PerTokenCastBackInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim::qsr::per_token_cast_back
