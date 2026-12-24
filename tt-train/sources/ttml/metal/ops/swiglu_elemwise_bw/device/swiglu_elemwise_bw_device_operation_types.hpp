// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/glu/glu_activation.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::swiglu_elemwise_bw::device {

// The activation whose gradients the op computes. alpha and limit are swigluoai's constants and compile-time
// constants of the compute kernel, so each pair gets its own program; for SiLU they keep their defaults.
struct SwigluElemwiseBwParams {
    GluActivation activation{};
};

struct SwigluElemwiseBwInputs {
    ttnn::Tensor gate;
    ttnn::Tensor up;
    ttnn::Tensor dL_dh;
    std::optional<ttnn::Tensor> preallocated_dgate = std::nullopt;
    std::optional<ttnn::Tensor> preallocated_dup = std::nullopt;
};

struct SwigluElemwiseBwResult {
    ttnn::Tensor dgate;
    ttnn::Tensor dup;
};

using SwigluElemwiseBwOutputSpecs = std::vector<tt::tt_metal::TensorSpec>;

// Backward-compat aliases for in-flight branches.
using operation_attributes_t = SwigluElemwiseBwParams;
using tensor_args_t = SwigluElemwiseBwInputs;
using tensor_return_value_t = SwigluElemwiseBwResult;
using spec_return_value_t = SwigluElemwiseBwOutputSpecs;

}  // namespace ttml::metal::ops::swiglu_elemwise_bw::device
