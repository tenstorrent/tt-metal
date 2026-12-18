// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct ClipGradsAttributes {
    float max_norm{1.0F};
    float p{2.0F};
};

struct ClipGradsTensorArgs {
    const std::vector<ttnn::Tensor>& grads;     // clipped in place
    const std::vector<ttnn::Tensor>& pow_sums;  // fp32 [k, 1, 1, 1]: one partial Sum[|g|^p] per tile
};

using ClipGradsTensorReturn = ttnn::Tensor;  // the norm, fp32 [1, 1]

using ClipGradsSpecReturn = tt::tt_metal::TensorSpec;

}  // namespace ttml::metal::ops::clip_grad_norm::device
