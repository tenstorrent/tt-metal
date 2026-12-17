// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/glu/glu_activation.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

struct SwigluElemwiseBwResult {
    ttnn::Tensor dL_dlinear1;
    ttnn::Tensor dL_dgate;
};

// Gradients of h = act(linear1, gate) for the upstream gradient dL_dprod, where `linear1` is the gate branch and
// `gate` the up branch: SiLU gating by default, or swigluoai with `activation` (its constants as
// check_swigluoai_constants asks).
SwigluElemwiseBwResult swiglu_elemwise_bw(
    const ttnn::Tensor& linear1,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& dL_dprod,
    const GluActivation& activation = {},
    const std::optional<ttnn::Tensor>& preallocated_dL_dlinear1 = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_dL_dgate = std::nullopt);

}  // namespace ttml::metal
