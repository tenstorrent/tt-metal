// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/tt_tensor_utils.hpp"
#include "test_utils/device_tensors.hpp"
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
// tiles as padding; batch 2D slices; or are one row of tiles (a norm weight).
inline const std::vector<std::vector<uint32_t>> kMixedGradShapes = {
    {1U, 1U, 32U, 32U},
    {1U, 1U, 64U, 128U},
    {1U, 1U, 20U, 80U},
    {1U, 1U, 17U, 56U},
    {1U, 3U, 5U, 7U},
    {2U, 1U, 96U, 33U},
    {1U, 1U, 1U, 4096U},
};

// A test-name suffix for a gradient dtype.
inline std::string dtype_name(ttnn::DataType dtype) {
    return dtype == ttnn::DataType::FLOAT32 ? "fp32" : "bf16";
}

// A gradient of values uniform in [-1, 1), stored as `dtype`, with kPaddingPoison in its tile padding.
inline ttnn::Tensor make_padded_grad(const std::vector<uint32_t>& shape, ttnn::DataType dtype, uint32_t seed) {
    const auto values = make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed);
    return ttnn::fill_implicit_tile_padding(to_device(values, dtype), kPaddingPoison);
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

}  // namespace ttml::test_utils
