// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// relu_max(x) = max(min(x, threshold), 0): two SFPSWAP min/max folds in place of two predicated
// blocks (SFPGT/SFPMOV/SFPENCC each), 9 -> 5 instructions per row when `threshold` is a literal or
// a constant register, 6 when it lives in a general LReg (SFPSWAP writes both operands, so the
// compiler copies the threshold first).
//
// The order is the one the predicated chain had -- threshold first, then the relu clamp -- and
// it is not interchangeable with min(max(x, 0), threshold): for threshold < 0 this form returns
// +0.0 on every lane (min(x, t) <= t < 0, then the clamp), the other would return the threshold.
// SFPSWAP orders FP32 by sign-magnitude, -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN, so
//   +NaN -> threshold (outranks every value, the min lands on the threshold)
//   -NaN -> +0.0      (ranks below every value, survives the min, the clamp takes it)
//   -0.0 -> +0.0      (ranks below +0.0)
// which is what the SFPGT/SFPSETCC chain returned as well; measured on Blackhole silicon, see
// test_eltwise_unary_sfpu_relu_max_threshold.
sfpi_inline sfpi::vFloat _relu_max_body_(sfpi::vFloat val, sfpi::vFloat threshold) {
    return sfpi::max(sfpi::min(val, threshold), 0.0f);
}

}  // namespace sfpu
}  // namespace ckernel
