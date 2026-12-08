// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Sum over every element of every gradient of |g|^p, on each device, as a [1, 1, 1, 1] fp32 tensor. The gradients
// share one dtype (bf16 or fp32) and one memory config; the padding of partial tiles is left out. The tiles of all
// gradients are split evenly over the cores, and the sum is accumulated in fp32 without passing through TF32.
ttnn::Tensor grad_pow_sum(const std::vector<ttnn::Tensor>& grads, float p);

}  // namespace ttml::metal
