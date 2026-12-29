// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "clip_grad_norm.hpp"

#include <cmath>

#include "device/clip_grads_device_operation.hpp"
#include "device/grad_pow_sum_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor grad_pow_sum(const std::vector<ttnn::Tensor>& grads, float p) {
    // Checked here too: without a tensor the launch cannot find the device and fails before the op's own checks.
    TT_FATAL(!grads.empty(), "GradPowSum: no gradients");
    return ttnn::prim::ttml_grad_pow_sum(grads, p);
}

ttnn::Tensor clip_grads(
    const std::vector<ttnn::Tensor>& grads, const std::vector<ttnn::Tensor>& pow_sums, float max_norm, float p) {
    // As in grad_pow_sum: the partial sums give the launch its device.
    TT_FATAL(!pow_sums.empty(), "ClipGrads: no partial sums");
    // Checked here rather than in the op's validation, which a program cache hit skips: max_norm is not in the key.
    TT_FATAL(
        std::isfinite(max_norm) && max_norm >= 0.0F,
        "ClipGrads: max_norm must be finite and non-negative, got {}",
        max_norm);
    return ttnn::prim::ttml_clip_grads(grads, pow_sums, max_norm, p);
}

}  // namespace ttml::metal
