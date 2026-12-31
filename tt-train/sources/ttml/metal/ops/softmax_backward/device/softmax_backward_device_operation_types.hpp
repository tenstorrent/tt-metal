// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttml::metal::ops::softmax_backward::device {

struct SoftmaxBackwardParams {
    uint32_t dim;
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
};

struct SoftmaxBackwardInputs {
    ttnn::Tensor softmax_output;
    ttnn::Tensor upstream_grad;
    std::optional<ttnn::Tensor> preallocated_output = std::nullopt;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

}  // namespace ttml::metal::ops::softmax_backward::device
