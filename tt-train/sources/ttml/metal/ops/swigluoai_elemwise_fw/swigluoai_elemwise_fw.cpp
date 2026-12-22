// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "swigluoai_elemwise_fw.hpp"

#include "device/swigluoai_elemwise_fw_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor swigluoai_elemwise_fw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    const float alpha,
    const float limit,
    const std::optional<ttnn::Tensor>& preallocated_output) {
    return ttnn::prim::ttml_swigluoai_elemwise_fw(gate, up, alpha, limit, preallocated_output);
}

}  // namespace ttml::metal
