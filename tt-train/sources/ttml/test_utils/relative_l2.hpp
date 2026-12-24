// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <limits>
#include <vector>

#include "xtensor/containers/xarray.hpp"
#include "xtensor/core/xmath.hpp"

namespace ttml::test_utils {

// ||a - b|| / ||b||: scale-invariant, so one bound holds across shapes where elementwise tolerances fail on the
// outliers of large tensors or on tiny reference values. 1e-2 is the usual bound for bf16 against an fp32 reference.
inline float relative_l2(const xt::xarray<float>& a, const xt::xarray<float>& b) {
    const float diff_l2 = std::sqrt(xt::sum(xt::square(a - b))());
    const float ref_l2 = std::sqrt(xt::sum(xt::square(b))());
    return diff_l2 / (ref_l2 + 1e-12F);
}

// relative_l2 against a double-precision host reference, summed in double.  `a` is any sized range of floats (a
// std::vector or an xt::xarray) in the reference's element order; a size mismatch returns infinity.
template <typename Range>
inline float relative_l2(const Range& a, const std::vector<double>& b) {
    if (static_cast<size_t>(a.size()) != b.size()) {
        return std::numeric_limits<float>::infinity();
    }
    double diff = 0.0;
    double ref = 0.0;
    auto actual = a.begin();
    for (const double expected : b) {
        const double d = static_cast<double>(*actual++) - expected;
        diff += d * d;
        ref += expected * expected;
    }
    return static_cast<float>(std::sqrt(diff) / (std::sqrt(ref) + 1e-12));
}

}  // namespace ttml::test_utils
