// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::grouped_dynamic_conv::device {

// What one call computes (see grouped_dynamic_conv.hpp for the math).
enum class GroupedDynamicConvMode : uint32_t {
    Forward = 0,      // out [B, 1, S, C]
    GradInput = 1,    // d input [B, 1, S, C]
    GradDynamic = 2,  // d dynamic_kernel [B, 1, S, K * Gp]
    GradBase = 3,     // fp32 partials of d base_kernel [row_splits, 1, K, C], summed over dim 0 by the caller
};

struct GroupedDynamicConvParams {
    GroupedDynamicConvMode mode{GroupedDynamicConvMode::Forward};
    uint32_t block_size{};
    uint32_t group_size{};
    uint32_t row_splits{1U};  // GradBase only: row runs per channel tile, one partial each
};

struct GroupedDynamicConvInputs {
    ttnn::Tensor input;                                      // [B, 1, S, C]
    ttnn::Tensor dynamic_kernel;                             // [B, 1, S, K * Gp]
    ttnn::Tensor base_kernel;                                // [1, 1, K, C]
    std::optional<ttnn::Tensor> grad_output = std::nullopt;  // [B, 1, S, C]; the gradient modes only
};

using operation_attributes_t = GroupedDynamicConvParams;
using tensor_args_t = GroupedDynamicConvInputs;
using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device
