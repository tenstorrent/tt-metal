// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/glu/glu_activation.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

struct SwigluElemwiseBwResult {
    ttnn::Tensor dgate;
    ttnn::Tensor dup;
};

// Gradients of h = act(gate, up) for the upstream gradient dL_dh: `dgate` for the branch that goes through the
// sigmoid, `dup` for the other one. SiLU gating by default, or swigluoai with `activation` (its constants as
// check_swigluoai_constants asks).
SwigluElemwiseBwResult swiglu_elemwise_bw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    const ttnn::Tensor& dL_dh,
    const GluActivation& activation = {},
    const std::optional<ttnn::Tensor>& preallocated_dgate = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_dup = std::nullopt);

}  // namespace ttml::metal
