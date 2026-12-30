// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "tt-metalium/data_formats/bfloat16.hpp"
#include "xtensor/containers/xarray.hpp"

// Moving test values between the host and the context's device.

namespace ttml::test_utils {

// `values` on the device in tiles as `dtype`, bf16 or fp32. A bf16 upload rounds them to nearest even.
inline ttnn::Tensor to_device(const xt::xarray<float>& values, ttnn::DataType dtype = ttnn::DataType::BFLOAT16) {
    auto* device = &ttml::autograd::ctx().get_device();
    return dtype == ttnn::DataType::FLOAT32 ? ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(values, device)
                                            : ttml::core::from_xtensor(values, device);
}

// `value` as bf16 bits, with a NaN as the quiet NaN: a float upload stores a NaN as +inf.
inline bfloat16 bf16_bits_of(float value) {
    return std::isnan(value) ? std::bit_cast<bfloat16>(uint16_t{0x7FC0U}) : bfloat16(value);
}

// A bf16 TILE tensor of `shape` on the device holding `values` bit for bit, NaN and subnormal patterns included: it
// is tilized on the host, which keeps every pattern.
inline ttnn::Tensor from_bf16_bits(const std::vector<bfloat16>& values, const ttnn::Shape& shape) {
    return ttnn::Tensor::from_vector(
        values,
        tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG)),
        &ttml::autograd::ctx().get_device());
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
