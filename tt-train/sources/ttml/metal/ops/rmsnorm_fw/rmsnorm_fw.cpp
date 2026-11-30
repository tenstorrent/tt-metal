// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rmsnorm_fw.hpp"

#include "core/sub_devices.hpp"
#include "device/rmsnorm_fw_device_operation.hpp"

namespace ttml::metal {

std::vector<std::optional<ttnn::Tensor>> rmsnorm_fw(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& gamma_tensor,
    bool return_intermediates,
    float epsilon,
    const std::optional<ttnn::Tensor>& gate_tensor) {
    auto result = ttnn::prim::ttml_rmsnorm_fw(
        input_tensor,
        gamma_tensor,
        gate_tensor,
        return_intermediates,
        epsilon,
        ttml::metal::ops::rmsnorm::kMaxRowSlices,
        /*preallocated_rms=*/std::nullopt,
        /*preallocated_output=*/std::nullopt,
        core::sub_core_grids());

    if (result.size() == 1U) {
        return {result[0], std::nullopt};
    }

    return {result[0], result[1]};
}

}  // namespace ttml::metal
