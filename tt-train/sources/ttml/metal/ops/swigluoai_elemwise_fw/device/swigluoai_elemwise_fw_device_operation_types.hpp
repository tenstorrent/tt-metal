// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/glu/glu_activation_common.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::swigluoai_elemwise_fw::device {

// h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g), g = min(gate, limit). Both are compile-time
// constants of the compute kernel, so each pair gets its own program.
struct SwigluoaiElemwiseFwParams {
    float alpha{kSwigluOaiDefaultAlpha};
    float limit{kSwigluOaiDefaultLimit};
};

struct SwigluoaiElemwiseFwInputs {
    ttnn::Tensor gate;
    ttnn::Tensor up;
    std::optional<ttnn::Tensor> preallocated_output = std::nullopt;
};

using operation_attributes_t = SwigluoaiElemwiseFwParams;
using tensor_args_t = SwigluoaiElemwiseFwInputs;

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = ttnn::Tensor;

}  // namespace ttml::metal::ops::swigluoai_elemwise_fw::device
