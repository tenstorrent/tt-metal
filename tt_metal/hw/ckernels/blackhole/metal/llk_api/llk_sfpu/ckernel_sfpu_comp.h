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
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_unary_int(int scalar) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt v = dst_reg[0];
        vInt val = 0;

        // a[i] != scalar
        if constexpr (COMP_MODE == SfpuType::unary_ne) {
            v_if(v != scalar) { val = 1; }
            v_endif;
        }
        // a[i] == scalar
        else if constexpr (COMP_MODE == SfpuType::unary_eq) {
            v_if(v == scalar) { val = 1; }
            v_endif;
        }
        dst_reg[0] = val;
        dst_reg++;
    }
}

template <SfpuType COMP_MODE>
sfpi_inline void apply_unary_int_comp(sfpi::vInt& v, int scalar, sfpi::vInt& out_val);

// a[i] != scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_ne>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    v_if(v != scalar) { out_val = 1; }
    v_endif;
}

// a[i] == scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_eq>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    v_if(v == scalar) { out_val = 1; }
    v_endif;
}

// a[i] > scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_gt>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    const sfpi::vInt s = scalar;
    v_if(v >= 0 && s < 0) { out_val = 1; }
    v_elseif(v < 0 && s >= 0) { out_val = 0; }
    v_elseif(v > s) { out_val = 1; }
    v_endif;
}

// a[i] < scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_lt>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    const sfpi::vInt s = scalar;
    v_if(v >= 0 && s < 0) { out_val = 0; }
    v_elseif(v < 0 && s >= 0) { out_val = 1; }
    v_elseif(v < s) { out_val = 1; }
    v_endif;
}

// a[i] >= scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_ge>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    const sfpi::vInt s = scalar;
    v_if(v >= 0 && s < 0) { out_val = 1; }
    v_elseif(v < 0 && s >= 0) { out_val = 0; }
    v_elseif(v >= s) { out_val = 1; }
    v_endif;
}

// a[i] <= scalar
template <>
sfpi_inline void apply_unary_int_comp<SfpuType::unary_le>(sfpi::vInt& v, int scalar, sfpi::vInt& out_val) {
    const sfpi::vInt s = scalar;
    v_if(v < 0 && s >= 0) { out_val = 1; }
    v_elseif(v >= 0 && s < 0) { out_val = 0; }
    v_elseif(v <= s) { out_val = 1; }
    v_else { out_val = 0; }
    v_endif;
}

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_comp_unary_int_(int scalar) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vInt val = 0;

        apply_unary_int_comp<COMP_MODE>(v, scalar, val);

        sfpi::dst_reg[0] = val;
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

        apply_unary_int_comp<COMP_MODE>(v, biased_scalar, val);

        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = val;
        sfpi::dst_reg++;
    }
}

template <SfpuType COMP_MODE>
sfpi_inline void apply_unary_float_comp(sfpi::vFloat v, sfpi::vFloat scalar, sfpi::vFloat& out_val);

// a[i] == scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_eq>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v == s) { out_val = 1.0f; }
    v_else { out_val = 0.0f; }
    v_endif;
}

// a[i] != scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_ne>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v == s) { out_val = 0.0f; }
    v_else { out_val = 1.0f; }
    v_endif;
}

// a[i] > scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_gt>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v > s) { out_val = 1.0f; }
    v_else { out_val = 0.0f; }
    v_endif;
}

// a[i] < scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_lt>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v < s) { out_val = 1.0f; }
    v_else { out_val = 0.0f; }
    v_endif;
}

// a[i] >= scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_ge>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v >= s) { out_val = 1.0f; }
    v_else { out_val = 0.0f; }
    v_endif;
}

// a[i] <= scalar
template <>
sfpi_inline void apply_unary_float_comp<SfpuType::unary_le>(sfpi::vFloat v, sfpi::vFloat s, sfpi::vFloat& out_val) {
    v_if(v <= s) { out_val = 1.0f; }
    v_else { out_val = 0.0f; }
    v_endif;
}

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
sfpi_inline void _calculate_comp_unary_(std::uint32_t value) {
    const sfpi::vFloat s = Converter::as_float(value);  // value is the threshold's fp32 bit pattern

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat val = 0.0f;

        apply_unary_float_comp<COMP_MODE>(v, s, val);

        sfpi::dst_reg[0] = val;
        sfpi::dst_reg++;
    }
}
}  // namespace sfpu
}  // namespace ckernel
