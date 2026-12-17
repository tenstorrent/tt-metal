// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "xtensor/containers/xarray.hpp"

// Moving test values between the host and the context's device.

namespace ttml::test_utils {

// `values` on the device in tiles as `dtype`, bf16 or fp32. A bf16 upload rounds them to nearest even.
inline ttnn::Tensor to_device(const xt::xarray<float>& values, ttnn::DataType dtype = ttnn::DataType::BFLOAT16) {
    auto* device = &ttml::autograd::ctx().get_device();
    return dtype == ttnn::DataType::FLOAT32 ? ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(values, device)
                                            : ttml::core::from_xtensor(values, device);
}

// The values single-device tensors hold, without their tile padding.
inline std::vector<xt::xarray<float>> host_values(const std::vector<ttnn::Tensor>& tensors) {
    std::vector<xt::xarray<float>> values;
    values.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        values.push_back(ttml::core::to_xtensor(tensor));
    }
    return values;
}

}  // namespace ttml::test_utils
