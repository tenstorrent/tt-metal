// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>

#include "per_token_cast_to_fp8_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim::qsr::per_token_cast_to_fp8 {

// Single factory for both input layouts. create_program_artifacts() reads the input layout and selects the
// ROW_MAJOR vs TILE work-split / kernel define internally (compute skips input tilization only for TILE);
// everything else is shared. ROW_MAJOR and TILE stay distinct program-cache entries because the default program
// hash covers the input's TensorSpec (which includes its layout).
//
// The I/O tensors are tensor bindings, which the framework re-binds on a cache hit.
struct PerTokenCastToFp8ProgramFactory {
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;

    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PerTokenCastToFp8Params& operation_attributes,
        const PerTokenCastToFp8Inputs& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

}  // namespace ttnn::experimental::prim::qsr::per_token_cast_to_fp8
