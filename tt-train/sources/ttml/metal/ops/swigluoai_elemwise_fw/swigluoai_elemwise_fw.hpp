// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "metal/common/glu/glu_activation_common.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// The swigluoai activation of two tensors of one shape (TILE bf16):
//   h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
// Returns h in the shape of `gate`. `alpha` must lie in [kSwigluOaiMinAlpha, kSwigluOaiMaxAlpha] and `limit` in
// (0, kSwigluOaiMaxLimit]. `preallocated_output` may be `gate` or `up` itself: the result then replaces it.
ttnn::Tensor swigluoai_elemwise_fw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    float alpha = kSwigluOaiDefaultAlpha,
    float limit = kSwigluOaiDefaultLimit,
    const std::optional<ttnn::Tensor>& preallocated_output = std::nullopt);

}  // namespace ttml::metal
