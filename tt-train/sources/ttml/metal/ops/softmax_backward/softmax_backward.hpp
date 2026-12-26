// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttml::metal {

/**
 * Softmax backward along `dim`: softmax_output * (grad - sum(softmax_output * grad, dim, keepdim=True)).
 *
 * One kernel runs the last dim in BFLOAT16 or FLOAT32. Other dims and BFLOAT8_B inputs run as a composite around it:
 * the dim is swapped with the last one and back, and BFLOAT8_B is computed in BFLOAT16. The result has the input's
 * dtype and memory config, or goes into `preallocated_output` (same shape and dtype, any memory config).
 * `sub_core_grids` limits the kernel's cores; the composite's transposes and typecasts use the full grid.
 */
ttnn::Tensor softmax_backward(
    const ttnn::Tensor& softmax_output,
    const ttnn::Tensor& grad,
    int32_t dim,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_output = std::nullopt);

}  // namespace ttml::metal
