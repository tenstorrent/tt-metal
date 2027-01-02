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

// Dst holds int32 in whatever encoding the caller put there, and ttnn's is two's complement,
// which is what the compares below assume. Named rather than left to sfpi's default, because
// that default is per-arch -- I32 here, SM32 (converting) on Wormhole.
inline constexpr sfpi::DataLayout INT_DEST_LAYOUT = sfpi::DataLayout::I32;

// Sign of an integer threshold. It is uniform across lanes, so it picks which of the integer
// forms below runs from outside the loop.
enum class ThresholdSign { Negative, Zero, Positive };

inline constexpr ThresholdSign threshold_sign_of(const int scalar) {
    return scalar < 0 ? ThresholdSign::Negative : scalar == 0 ? ThresholdSign::Zero : ThresholdSign::Positive;
}

// Int32 relu_min; the float one is llk::sfpu::Relu.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _relu_min_impl_(const int iterations, const sfpi::vInt threshold, const ThresholdSign threshold_sign) {
    // A plain `a < threshold` is not a safe compare over the full int32 range: the signed compare
    // subtracts, so it inverts its answer once the operands are 2^31 or more apart. Splitting on the
    // sign of the threshold leaves only same-sign operands to it, whose difference cannot overflow.
    // Wormhole compares differently and needs no split.
    if (threshold_sign == ThresholdSign::Negative) {
        for (int d = 0; d < iterations; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>();
            // a >= 0 > threshold keeps a, so only the negative lanes can lose, and there both operands
            // are negative.
            v_if(a < 0) {
                v_if(a < threshold) { a = threshold; }
                v_endif;
            }
            v_endif;
            sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>() = a;
            sfpi::dst_reg++;
        }
    } else if (threshold_sign == ThresholdSign::Zero) {
        // The sign test is the whole compare, which is the form relu_tile_int32 takes.
        for (int d = 0; d < iterations; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>();
            v_if(a < 0) { a = threshold; }
            v_endif;
            sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>() = a;
            sfpi::dst_reg++;
        }
    } else {
        for (int d = 0; d < iterations; d++) {
            sfpi::vInt a = sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>();
            // Lifting the negative lanes to a positive threshold first is the whole answer for them, and
            // it leaves only non-negative operands to the compare.
            v_if(a < 0) { a = threshold; }
            v_endif;
            v_if(a < threshold) { a = threshold; }
            v_endif;
            sfpi::dst_reg[0].mode<INT_DEST_LAYOUT>() = a;
            sfpi::dst_reg++;
        }
    }
}

// Wrapper
template <typename VectorType, bool APPROXIMATION_MODE, int ITERATIONS, typename T>
inline void _relu_min_(T threshold) {
    static_assert(std::is_same_v<VectorType, sfpi::vInt>, "VectorType must be sfpi::vInt");
    static_assert(std::is_same_v<T, std::uint32_t>, "Threshold type must be uint32_t");

    const int scalar = static_cast<int>(threshold);
    _relu_min_impl_<APPROXIMATION_MODE, ITERATIONS>(ITERATIONS, scalar, threshold_sign_of(scalar));
}

// Full-range unsigned clamp against a threshold, shared by relu_min and relu_max/relu6.
// IS_LOWER_BOUND selects the path:
//   IS_LOWER_BOUND == true -> relu_min: result = max(x, threshold)
//   IS_LOWER_BOUND == false -> relu_max/relu6: result = min(x, threshold)
//
// For U32 we can't do a plain vUInt compare (it subtracts and tests the sign, which overflows for
// operands >= 2^31 apart). Instead we use the hardware sign-magnitude min/max (SFPSWAP).
// When threshold MSB = 0, invert operands (~x, ~t) so that unsigned order maps to sign magnitude
// order, run min/max, then invert the result back.
// When threshold MSB = 1, raw bits already sort correctly under sign-magnitude with min/max roles swapped.
template <bool APPROXIMATION_MODE, bool IS_LOWER_BOUND, DataFormat FORMAT, int ITERATIONS = 8>
inline void relu_clamp_uint(uint threshold) {
    static_assert(
        FORMAT == DataFormat::UInt32 || FORMAT == DataFormat::UInt16,
        "relu_clamp_uint requires DataFormat::UInt32 or UInt16 (uint8 dispatches through UInt32)");
    constexpr sfpi::DataLayout LAYOUT = (FORMAT == DataFormat::UInt16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::U32;
    if constexpr (LAYOUT == sfpi::DataLayout::U32) {
        // relu_min needs max(x, t) and relu_max/relu6 needs min(x, t)
        constexpr bool WANT_MAX = IS_LOWER_BOUND;
        const vUInt t = static_cast<unsigned>(threshold);
        if (static_cast<int>(threshold) >= 0) {
            // threshold MSB = 0: invert operands
            const vSMag nt = sfpi::as<vSMag>(~t);
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vUInt raw = dst_reg[0].mode<LAYOUT>();
                vSMag x = sfpi::as<vSMag>(~raw);
                vUInt r = sfpi::as<vUInt>(WANT_MAX ? sfpi::max(x, nt) : sfpi::min(x, nt));
                dst_reg[0].mode<LAYOUT>() = ~r;  // invert the result back
                dst_reg++;
            }
        } else {
            // threshold MSB = 1: SM min/max applies directly
            const vSMag ts = sfpi::as<vSMag>(t);
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vUInt raw = dst_reg[0].mode<LAYOUT>();
                vSMag x = sfpi::as<vSMag>(raw);
                dst_reg[0].mode<LAYOUT>() = sfpi::as<vUInt>(WANT_MAX ? sfpi::min(x, ts) : sfpi::max(x, ts));
                dst_reg++;
            }
        }
    } else {
        // U16: operands are < 2^16, so the direct vUInt compare cannot overflow.
        const vUInt t = static_cast<unsigned>(threshold);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            vUInt x = dst_reg[0].mode<LAYOUT>();
            if constexpr (IS_LOWER_BOUND) {
                v_if(x < t) { x = t; }
                v_endif;
            } else {
                v_if(x > t) { x = t; }
                v_endif;
            }
            dst_reg[0].mode<LAYOUT>() = x;
            dst_reg++;
        }
    }
}

// Signed int32 clamp against a threshold, shared by relu_min and relu_max/relu6.
// IS_LOWER_BOUND selects the path:
//   IS_LOWER_BOUND == true -> relu_min: result = max(x, threshold)
//   IS_LOWER_BOUND == false -> relu_max/relu6: result = max(0, min(x, threshold))
//
// Load/store as signed 2's complement (DataLayout::I32). Since the sign-magnitude SFPSWAP path cannot
// represent -2^31 (0x80000000 is -0), we use the plain int32 compare.
template <bool APPROXIMATION_MODE, bool IS_LOWER_BOUND, int ITERATIONS = 8>
inline void relu_clamp_int(uint threshold) {
    const vInt t = static_cast<int>(threshold);
    const bool is_pos_threshold = static_cast<int>(threshold) >= 0;
    if constexpr (IS_LOWER_BOUND) {
        // relu_min: max(x, threshold)
        if (is_pos_threshold) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                // v_if(x < 0) is NOT redundant: the SFPU signed compare subtracts and tests the sign,
                // which overflows when x and t are >= 2^31 apart and wrongly gives x>=t. Lifting negatives
                // up to t first leaves only non-negative lanes for the x < t compare, which then cannot overflow.
                v_if(x < 0) { x = t; }
                v_endif;
                v_if(x < t) { x = t; }
                v_endif;
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        } else {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                v_if(x < 0) {
                    v_if(x < t) { x = t; }
                    v_endif;
                }
                v_endif;
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        }
    } else {
        // relu_max/relu6: max(0, min(x, threshold))
        if (is_pos_threshold) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                v_if(x < 0) { x = 0; }
                v_endif;
                v_if(x > t) { x = t; }
                v_endif;
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        } else {
            // threshold < 0: max(0, min(x, threshold)) == 0 for every lane
            const vInt zero = 0;
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                dst_reg[0].mode<sfpi::DataLayout::I32>() = zero;
                dst_reg++;
            }
        }
    }
}

}  // namespace sfpu
}  // namespace ckernel
