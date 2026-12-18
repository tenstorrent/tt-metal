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

// Clips the gradients in place to max_norm, which must be finite and non-negative. pow_sums hold the partial sums of
// |g|^p over all gradients of the model, one fp32 value per tile ([k, 1, 1, 1] each: grad_pow_sum outputs, gathered
// across devices where a gradient is sharded). The norm is (sum of all partials)^(1/p), +inf if that sum is not finite,
// and every gradient is multiplied by min(max_norm / (norm + 1e-6), 1) in fp32, unless that is exactly 1. Every core
// computes the norm from the partials itself, so nothing goes back to the host. Returns the norm as a [1, 1] fp32
// tensor; with no gradients it only computes the norm.
ttnn::Tensor clip_grads(
    const std::vector<ttnn::Tensor>& grads, const std::vector<ttnn::Tensor>& pow_sums, float max_norm, float p);

}  // namespace ttml::metal
