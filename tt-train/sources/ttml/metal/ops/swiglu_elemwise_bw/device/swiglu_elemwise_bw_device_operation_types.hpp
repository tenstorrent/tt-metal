// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/glu_activation.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::swiglu_elemwise_bw::device {

// The activation whose gradients the op computes. alpha and limit are swigluoai's constants and compile-time
// constants of the compute kernel, so each pair gets its own program; for SiLU they keep their defaults.
struct SwigluElemwiseBwParams {
    GluActivationKind activation{GluActivationKind::Silu};
    float alpha{kSwigluOaiDefaultAlpha};
    float limit{kSwigluOaiDefaultLimit};
};

struct SwigluElemwiseBwInputs {
    ttnn::Tensor linear1;
    ttnn::Tensor gate;
    ttnn::Tensor dL_dprod;
    std::optional<ttnn::Tensor> preallocated_dL_dlinear1 = std::nullopt;
    std::optional<ttnn::Tensor> preallocated_dL_dgate = std::nullopt;
};

struct SwigluElemwiseBwResult {
    ttnn::Tensor dL_dlinear1;
    ttnn::Tensor dL_dgate;
};

using SwigluElemwiseBwOutputSpecs = std::vector<tt::tt_metal::TensorSpec>;

// Backward-compat aliases for in-flight branches.
using operation_attributes_t = SwigluElemwiseBwParams;
using tensor_args_t = SwigluElemwiseBwInputs;
using tensor_return_value_t = SwigluElemwiseBwResult;
using spec_return_value_t = SwigluElemwiseBwOutputSpecs;

}  // namespace ttml::metal::ops::swiglu_elemwise_bw::device
