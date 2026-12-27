// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "test_utils/device_tensors.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "xtensor/containers/xarray.hpp"

// Helpers for the gradient norm and clipping tests.

namespace ttml::test_utils {

// Relative error allowed for a sum of |g|^p or a norm against fp64. The device squares, adds and scales in fp32,
// rounding to nearest, so for random data the rounding errors mostly cancel: the bound is about ten standard
// deviations of the expected error, not a worst case, which data whose roundings all go one way could exceed.
inline constexpr double kNormRtol = 1e-6;

// The value gradient tests put in tile padding, so that any of it leaking into a norm shows.
inline constexpr float kPaddingPoison = 1000.0F;

// Gradient shapes that fill their tiles; leave rows, columns (fewer or more than a face's 16) or both of their last
// tiles as padding; batch 2D slices; are one row of tiles (a norm weight); or have 1, 2, 3 or 5 dims.
inline const std::vector<std::vector<uint32_t>> kMixedGradShapes = {
    {1U, 1U, 32U, 32U},
    {1U, 1U, 64U, 128U},
    {1U, 1U, 20U, 80U},
    {1U, 1U, 17U, 56U},
    {1U, 3U, 5U, 7U},
    {2U, 1U, 96U, 33U},
    {1U, 1U, 1U, 4096U},
    {100U},
    {40U, 70U},
    {3U, 20U, 50U},
    {2U, 1U, 2U, 33U, 40U},
};

// A test-name suffix for a gradient dtype.
inline std::string dtype_name(ttnn::DataType dtype) {
    return dtype == ttnn::DataType::FLOAT32 ? "fp32" : "bf16";
}

// A gradient of values uniform in [-1, 1), stored as `dtype` in tiles, with kPaddingPoison in its tile padding. The
// padding is filled as the values are tiled, which, unlike fill_implicit_tile_padding, works for 1D gradients too.
inline ttnn::Tensor make_padded_grad(const std::vector<uint32_t>& shape, ttnn::DataType dtype, uint32_t seed) {
    const auto values = make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed);
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(ttsl::make_const_span(shape)),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(
        std::vector<float>(values.begin(), values.end()),
        spec,
        &ttml::autograd::ctx().get_device(),
        std::nullopt,
        kPaddingPoison);
}

// Sum[|v|^p] in fp64.
inline double pow_sum_fp64(const xt::xarray<float>& values, double p) {
    double sum = 0.0;
    for (const float value : values) {
        const double magnitude = std::abs(static_cast<double>(value));
        sum += p == 2.0 ? magnitude * magnitude : (p == 1.0 ? magnitude : std::pow(magnitude, p));
    }
    return sum;
}

inline double pow_sum_fp64(const std::vector<xt::xarray<float>>& values, double p) {
    double sum = 0.0;
    for (const auto& tensor_values : values) {
        sum += pow_sum_fp64(tensor_values, p);
    }
    return sum;
}

// Element 0 of a single-device tensor, such as an op's one-value result.
inline float first_value(const ttnn::Tensor& tensor) {
    return ttml::core::to_vector(tensor).front();
}

// A trainable parameter whose gradient is `grad`. clip_grad_norm reads each parameter's placement from its value, so
// the value is placed like the gradient, as in a real model.
inline ttml::autograd::TensorPtr make_param(const ttnn::Tensor& grad) {
    auto value = ttml::core::zeros(grad.logical_shape(), grad.device());
    value.update_tensor_topology(grad.tensor_topology());
    auto param = ttml::autograd::create_tensor(value);
    param->set_grad(grad);
    param->set_requires_grad(true);
    return param;
}

// The fp32 norm clip_grad_norm returned, on each device: get_value() would give its bf16 view.
inline std::vector<float> norm_values(const ttml::autograd::TensorPtr& norm) {
    std::vector<float> values;
    for (const auto& device_values : ttml::core::to_xtensor(
             norm->get_value(ttml::autograd::PreferredPrecision::NATIVE), ttml::core::IdentityComposer{})) {
        values.push_back(device_values.flat(0));
    }
    return values;
}

// norm_values on a single device.
inline float norm_value(const ttml::autograd::TensorPtr& norm) {
    const auto values = norm_values(norm);
    EXPECT_EQ(values.size(), 1U);
    return values.front();
}

// g * coef as the device computes it: an fp32 product rounded to nearest even, which for bf16 gradients the packer
// then rounds to bf16 to nearest with ties away from zero.
inline float device_scaled(float value, float coef, ttnn::DataType dtype) {
    const float product = value * coef;
    if (dtype == ttnn::DataType::FLOAT32) {
        return product;
    }
    return std::bit_cast<float>((std::bit_cast<uint32_t>(product) + 0x8000U) & 0xFFFF0000U);
}

// Every element of `after` must be its element of `before` times one coefficient, rounded as device_scaled() does,
// bit for bit. The device takes the coefficient max_norm / (norm + 1e-6) in fp32 with its own reciprocal, so it is
// looked for within two ulps of the host's (an observed bound, not a derived one).
inline void expect_scaled_by_one_coefficient(
    const std::vector<xt::xarray<float>>& before,
    const std::vector<xt::xarray<float>>& after,
    float max_norm,
    float norm,
    ttnn::DataType dtype) {
    ASSERT_EQ(before.size(), after.size());
    const float coef = max_norm / (norm + 1e-6F);
    std::vector<float> candidates{coef};
    float lower = coef;
    float upper = coef;
    for (int ulps = 0; ulps < 2; ++ulps) {
        lower = std::nextafter(lower, 0.0F);
        upper = std::nextafter(upper, 2.0F);
        candidates.push_back(lower);
        candidates.push_back(upper);
    }
    std::size_t fewest_mismatches = 0U;
    for (std::size_t c = 0; c < candidates.size(); ++c) {
        std::size_t mismatches = 0U;
        for (std::size_t t = 0; t < before.size(); ++t) {
            xt::xarray<float> expected = before[t];
            std::transform(expected.begin(), expected.end(), expected.begin(), [&](float value) {
                return device_scaled(value, candidates[c], dtype);
            });
            mismatches += count_bit_mismatches(expected, after[t]);
        }
        fewest_mismatches = c == 0U ? mismatches : std::min(fewest_mismatches, mismatches);
        if (fewest_mismatches == 0U) {
            break;
        }
    }
    EXPECT_EQ(fewest_mismatches, 0U) << "no single coefficient within two ulps of " << coef
                                     << " explains the scaled gradients";
}

}  // namespace ttml::test_utils
