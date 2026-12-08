// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "clip_grad_norm.hpp"

#include "device/grad_pow_sum_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor grad_pow_sum(const std::vector<ttnn::Tensor>& grads, float p) {
    // Checked here too: without a tensor the launch cannot find the device and fails before the op's own checks.
    TT_FATAL(!grads.empty(), "GradPowSum: no gradients");
    return ttnn::prim::ttml_grad_pow_sum(grads, p);
}

}  // namespace ttml::metal
