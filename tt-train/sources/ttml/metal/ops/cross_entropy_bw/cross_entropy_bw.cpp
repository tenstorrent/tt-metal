// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "cross_entropy_bw.hpp"

#include "core/sub_devices.hpp"
#include "device/cross_entropy_bw_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor cross_entropy_bw(
    const ttnn::Tensor& input_tensor, const ttnn::Tensor& target_tensor, const ttnn::Tensor& grad, float scaler) {
    const auto sub_core_grids = core::sub_core_grids();
    const auto dloss_dinput = ttnn::prim::ttml_cross_entropy_bw(
        input_tensor, target_tensor, scaler, /*preallocated_output=*/std::nullopt, sub_core_grids);
    constexpr ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> none{};
    return ttnn::multiply(
        dloss_dinput, grad, std::nullopt, std::nullopt, std::nullopt, none, none, none, std::nullopt, sub_core_grids);
}

}  // namespace ttml::metal
