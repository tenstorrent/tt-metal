// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct GradPowSumAttributes {
    float p{2.0F};
};

struct GradPowSumTensorArgs {
    const std::vector<ttnn::Tensor>& grads;
};

using GradPowSumTensorReturn = ttnn::Tensor;

using GradPowSumSpecReturn = tt::tt_metal::TensorSpec;

}  // namespace ttml::metal::ops::clip_grad_norm::device
