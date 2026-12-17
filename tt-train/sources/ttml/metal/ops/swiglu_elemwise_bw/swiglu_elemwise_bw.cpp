// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "swiglu_elemwise_bw.hpp"

#include "device/swiglu_elemwise_bw_device_operation.hpp"

namespace ttml::metal {

SwigluElemwiseBwResult swiglu_elemwise_bw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    const ttnn::Tensor& dL_dh,
    const GluActivation& activation,
    const std::optional<ttnn::Tensor>& preallocated_dgate,
    const std::optional<ttnn::Tensor>& preallocated_dup) {
    const auto result =
        ttnn::prim::ttml_swiglu_elemwise_bw(gate, up, dL_dh, activation, preallocated_dgate, preallocated_dup);
    return SwigluElemwiseBwResult{.dgate = result.dgate, .dup = result.dup};
}

}  // namespace ttml::metal
