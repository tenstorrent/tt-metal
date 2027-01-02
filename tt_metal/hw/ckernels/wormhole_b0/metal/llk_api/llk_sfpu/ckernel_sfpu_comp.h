// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "ckernel_sfpu_is_fp16_zero.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_sfpu_types.h"
#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {
// These constants and function should ideally go to SFPI
// Copied from ckernel_sfpu_int_sum.h to avoid dependency complications
#ifndef SFPU_SIGN_MAG_TO_TWOS_COMP_DEFINED
#define SFPU_SIGN_MAG_TO_TWOS_COMP_DEFINED

#define BIT_MASK_32 0xFFFFFFFF
#define SIGN 0x80000000
#define MAGNITUDE 0x7FFFFFFF

// Convert from sign-magnitude to two's complement format
sfpi_inline vInt sfpu_sign_mag_to_twos_comp(vInt value) {
    v_if(value & SIGN) {
        vInt magnitude = value & MAGNITUDE;
        value = (~magnitude + 1) & BIT_MASK_32;
    }
    v_endif;
    return value;
}

#endif  // SFPU_SIGN_MAG_TO_TWOS_COMP_DEFINED

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_unary_int(int scalar) {
    // Equality is a compare of the 32-bit words, so the tile word is loaded as stored
    // (DataLayout::I32, SFPLOAD INT32). The default vInt load (INT32_SM) converts the word from
    // sign-magnitude to two's complement on the way in, and the explicit conversion this kernel
    // used to apply on top of it undid that for every word except 0x80000000, which the load turns
    // into 0: a tile value of INT32_MIN compared equal to 0 and unequal to its own scalar.
    vInt s = scalar;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt v = dst_reg[0].mode<sfpi::DataLayout::I32>();
        vInt val = 0;

        if constexpr (COMP_MODE == SfpuType::unary_ne) {
            v_if(v != s) { val = 1; }
            v_endif;
        } else if constexpr (COMP_MODE == SfpuType::unary_eq) {
            v_if(v == s) { val = 1; }
            v_endif;
        }

        dst_reg[0].mode<sfpi::DataLayout::I32>() = val;
        dst_reg++;
    }
}

template <SfpuType COMP_MODE>
sfpi_inline void apply_unary_comp_int(sfpi::vInt& val, const sfpi::vInt& v, const int scalar);

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_ne>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    val = 0;
    v_if(v != scalar) { val = 1; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_eq>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    val = 0;
    v_if(v == scalar) { val = 1; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_gt>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    // Unfortunately the compiler doesn't generate correct compares
    // (#14598)
    sfpi::vInt s = scalar;

    val = 0;
    v_if((v ^ s) >= 0) {
        // Same sign, compare is good
        v_if(v > s) { val = 1; }
        v_endif;
    }
    v_elseif(v >= 0) { val = 1; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_lt>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    sfpi::vInt s = scalar;

    val = 0;
    v_if((v ^ s) >= 0) {
        // Same sign, compare is good
        v_if(v < s) { val = 1; }
        v_endif;
    }
    v_elseif(v < 0) { val = 1; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_ge>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    sfpi::vInt s = scalar;

    val = 0;
    v_if((v ^ s) >= 0) {
        // Same sign, compare is good
        v_if(v >= s) { val = 1; }
        v_endif;
    }
    v_elseif(v >= 0) { val = 1; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_int<SfpuType::unary_le>(sfpi::vInt& val, const sfpi::vInt& v, const int scalar) {
    sfpi::vInt s = scalar;

    val = 0;
    v_if((v ^ s) >= 0) {
        // Same sign, compare is good
        v_if(v <= s) { val = 1; }
        v_endif;
    }
    v_elseif(v < 0) { val = 1; }
    v_endif;
}

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_comp_unary_int_(int scalar) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::vInt val = 0;

        apply_unary_comp_int<COMP_MODE>(val, v, scalar);

        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = val;
        sfpi::dst_reg++;
    }
}

// Unsigned order maps onto signed order once the sign bit of both operands is flipped:
// a <u b  <=>  (a ^ 0x80000000) <s (b ^ 0x80000000). eq / ne only test bit equality and need no flip.
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
sfpi_inline void calculate_comp_unary_uint32(const std::uint32_t scalar) {
    static_assert(
        COMP_MODE == SfpuType::unary_eq || COMP_MODE == SfpuType::unary_ne || COMP_MODE == SfpuType::unary_gt ||
            COMP_MODE == SfpuType::unary_ge || COMP_MODE == SfpuType::unary_lt || COMP_MODE == SfpuType::unary_le,
        "calculate_comp_unary_uint32 supports only unary_eq, unary_ne, unary_gt, unary_ge, unary_lt and unary_le");
    constexpr bool is_equality = COMP_MODE == SfpuType::unary_eq || COMP_MODE == SfpuType::unary_ne;
    constexpr std::uint32_t sign_bit = 0x80000000u;
    const int biased_scalar = static_cast<int>(is_equality ? scalar : scalar ^ sign_bit);
    const sfpi::vInt sign_mask = static_cast<int>(sign_bit);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        if constexpr (!is_equality) {
            v = v ^ sign_mask;
        }
        sfpi::vInt val = 0;

        apply_unary_comp_int<COMP_MODE>(val, v, biased_scalar);

        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = val;
        sfpi::dst_reg++;
    }
}

template <SfpuType COMP_MODE>
sfpi_inline void apply_unary_comp_float(sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s);

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_eq>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 0.0f;
    v_if(v == s) { val = 1.0f; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_ne>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 1.0f;
    v_if(v == s) { val = 0.0f; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_gt>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 0.0f;
    v_if(v > s) { val = 1.0f; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_lt>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 0.0f;
    v_if(v < s) { val = 1.0f; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_ge>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 0.0f;
    v_if(v >= s) { val = 1.0f; }
    v_endif;
}

template <>
sfpi_inline void apply_unary_comp_float<SfpuType::unary_le>(
    sfpi::vFloat& val, const sfpi::vFloat& v, const sfpi::vFloat& s) {
    val = 0.0f;
    v_if(v <= s) { val = 1.0f; }
    v_endif;
}

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_comp_unary_(std::uint32_t value) {
    const sfpi::vFloat s = Converter::as_float(value);  // value is the threshold's fp32 bit pattern

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat val;

        apply_unary_comp_float<COMP_MODE>(val, v, s);

        sfpi::dst_reg[0] = val;
        sfpi::dst_reg++;
    }
}
}  // namespace sfpu
}  // namespace ckernel
