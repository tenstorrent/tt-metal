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
inline void equal_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void greater_than_equal_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void greater_than_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void less_than_equal_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void less_than_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

inline void not_equal_zero_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

/**
 * @brief Float comparison-to-zero over a tile, written as 1.0 / 0.0: eqz, nez, ltz, gtz, gez, lez.
 *
 * Every mode takes its compare as a lane mask: SFPGT / SFPLE with instr_mod1 = 8 write all ones or
 * all zeros to the destination LREG instead of setting the lane flags. The mask is ANDed with the
 * bits of 1.0 and stored once, so a row has one Dest store, no default store and no SFPENCC.
 *
 * SFPGT / SFPLE order their operands as sign-magnitude words (-0 <= +0, a NaN lies beyond the
 * infinity of its sign). The results are IEEE: +-0 equal zero and a NaN of either sign compares
 * false, except in nez.
 *  - eqz / nez: |v| <= 0, |v| > 0.
 *  - gtz: v is in [+tiny, +inf], bits [1, 0x7F800000]. 0 - v as a two's-complement word puts exactly
 *    those in [0x80800000, 0xFFFFFFFF], the words that order at or below -FLT_MIN. +NaN lands in
 *    the negative denormals, +-0 on +-0 and every negative v on a positive word.
 *  - ltz: v is in [-tiny, -inf], bits [0x80000001, 0xFF800000]. 0x80000000 - v puts those in the same
 *    [0x80800000, 0xFFFFFFFF]; -NaN lands in the negative denormals.
 *  - gez / lez: the 1-lanes are two bit intervals (gez: [+0, +inf] plus -0), so two compares:
 *    gez = (-v <= 0) AND (v <= +inf), lez = (v <= 0) AND (-v <= +inf). The first takes both zeros
 *    and the whole half-line, the second drops the NaN of that sign.
 *
 * Raw TTI: sfpi::mask() only takes a compare of two registers of one type, and the integer view of
 * a DEFAULT-mode load has no sfpi spelling (.mode<I32>() turns the load into a 32-bit Dest read,
 * which differs on a 16-bit Dest).
 *
 * @tparam APPROXIMATION_MODE: Unused; kept for dispatcher signature symmetry.
 * @tparam COMP_MODE: One of the six comparison-to-zero SfpuType modes.
 * @tparam ITERATIONS: Number of SFPU iterations (two Dest rows each).
 */
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp() {
    static_assert(
        COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero ||
            COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero ||
            COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero,
        "calculate_comp: COMP_MODE must be one of the six comparison-to-zero SfpuType modes");

    constexpr std::uint32_t V = p_sfpu::LREG0;
    constexpr std::uint32_t NEG_V = p_sfpu::LREG1;
    constexpr std::uint32_t BOUND = p_sfpu::LREG5;
    constexpr std::uint32_t SIGN_BIT = p_sfpu::LREG6;
    constexpr std::uint32_t BFLOAT16_INF = 0x7f80;
    constexpr std::uint32_t BFLOAT16_NEG_FLT_MIN = 0x8080;  // 0x80800000, the largest negative normal
    constexpr std::uint32_t BFLOAT16_NEG_ZERO = 0x8000;
    // instr_mod1: write the lane mask to lreg_dest instead of setting the lane flags.
    constexpr std::uint32_t SFPGT_MOD1_SET_VD = 8;
    constexpr std::uint32_t SFPLE_MOD1_SET_VD = 8;
    constexpr std::uint32_t VC_MINUS_VD = sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE;

    // Constants, loaded once per call.
    if constexpr (COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero) {
        TTI_SFPLOADI(BOUND, sfpi::SFPLOADI_MOD0_FLOATB, BFLOAT16_NEG_FLT_MIN);
    } else if constexpr (
        COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero) {
        TTI_SFPLOADI(BOUND, sfpi::SFPLOADI_MOD0_FLOATB, BFLOAT16_INF);
    }
    if constexpr (COMP_MODE == SfpuType::less_than_zero) {
        TTI_SFPLOADI(SIGN_BIT, sfpi::SFPLOADI_MOD0_FLOATB, BFLOAT16_NEG_ZERO);
    }

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(V, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);

        // SFPSETSGN instr_mod1 = 1 takes the sign from imm12 (0): V = |v|.
        if constexpr (COMP_MODE == SfpuType::equal_zero) {
            TTI_SFPSETSGN(0 /*imm12_math*/, V, V, 1 /*instr_mod1*/);
            TTI_SFPLE(0 /*imm12_math*/, p_sfpu::LCONST_0, V, SFPLE_MOD1_SET_VD);
        } else if constexpr (COMP_MODE == SfpuType::not_equal_zero) {
            TTI_SFPSETSGN(0 /*imm12_math*/, V, V, 1 /*instr_mod1*/);
            TTI_SFPGT(0 /*imm12_math*/, p_sfpu::LCONST_0, V, SFPGT_MOD1_SET_VD);
        } else if constexpr (COMP_MODE == SfpuType::greater_than_zero) {
            TTI_SFPIADD(0 /*imm12_math*/, p_sfpu::LCONST_0, V, VC_MINUS_VD);
            TTI_SFPLE(0 /*imm12_math*/, BOUND, V, SFPLE_MOD1_SET_VD);
        } else if constexpr (COMP_MODE == SfpuType::less_than_zero) {
            TTI_SFPIADD(0 /*imm12_math*/, SIGN_BIT, V, VC_MINUS_VD);
            TTI_SFPLE(0 /*imm12_math*/, BOUND, V, SFPLE_MOD1_SET_VD);
        } else if constexpr (COMP_MODE == SfpuType::greater_than_equal_zero) {
            TTI_SFPMOV(0 /*imm12_math*/, V, NEG_V, sfpi::SFPMOV_MOD1_COMPSIGN);
            TTI_SFPLE(0 /*imm12_math*/, p_sfpu::LCONST_0, NEG_V, SFPLE_MOD1_SET_VD);
            TTI_SFPLE(0 /*imm12_math*/, BOUND, V, SFPLE_MOD1_SET_VD);
            TTI_SFPAND(0 /*imm12_math*/, NEG_V, V, 0 /*instr_mod1*/);
        } else {
            TTI_SFPMOV(0 /*imm12_math*/, V, NEG_V, sfpi::SFPMOV_MOD1_COMPSIGN);
            TTI_SFPLE(0 /*imm12_math*/, p_sfpu::LCONST_0, V, SFPLE_MOD1_SET_VD);
            TTI_SFPLE(0 /*imm12_math*/, BOUND, NEG_V, SFPLE_MOD1_SET_VD);
            TTI_SFPAND(0 /*imm12_math*/, NEG_V, V, 0 /*instr_mod1*/);
        }

        // All ones or all zeros -> the bits of 1.0 or 0.0.
        TTI_SFPAND(0 /*imm12_math*/, p_sfpu::LCONST_1, V, 0 /*instr_mod1*/);
        TTI_SFPSTORE(V, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    }
}

/**
 * @brief Int32 comparison-to-zero over a tile, written as 1 / 0 Int32.
 *
 * None of the modes needs a predicated select:
 *  - gtz / lez are one compare against zero, taken as a lane mask (all ones or all zeros) and
 *    shifted down to its top bit. The compare orders sign-magnitude words, which agrees with two's complement on which
 *    side of zero a word lies: every word with the sign bit set, INT32_MIN included, is <= 0.
 *  - ltz is the sign bit shifted down, gez the sign bit of the complement.
 *  - eqz is the leading-zero count shifted down by 5 (the count is 32 only for 0); nez is the sign
 *    bit of (count - 32).
 */
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_int() {
    static_assert(
        COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero ||
            COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero ||
            COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero,
        "calculate_comp_int: COMP_MODE must be one of the six comparison-to-zero SfpuType modes");
    const sfpi::vSMag zero = 0;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vUInt r;

        if constexpr (COMP_MODE == SfpuType::greater_than_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(v) > zero)) >> 31;
        } else if constexpr (COMP_MODE == SfpuType::less_than_equal_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(v) <= zero)) >> 31;
        } else if constexpr (COMP_MODE == SfpuType::less_than_zero) {
            r = sfpi::as<sfpi::vUInt>(v) >> 31;
        } else if constexpr (COMP_MODE == SfpuType::greater_than_equal_zero) {
            r = ~sfpi::as<sfpi::vUInt>(v) >> 31;
        } else if constexpr (COMP_MODE == SfpuType::equal_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::lz(v)) >> 5;
        } else {
            r = sfpi::as<sfpi::vUInt>(sfpi::as<sfpi::vInt>(sfpi::lz(v)) - 32) >> 31;
        }

        sfpi::dst_reg[0] = sfpi::as<sfpi::vInt>(r);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_uint16() {
    static_assert((COMP_MODE == SfpuType::equal_zero) or (COMP_MODE == SfpuType::not_equal_zero));
    // UInt16 values live in the low 16 bits of the dest word; DataLayout::U16 loads/stores them
    // directly (SFPLOAD/SFPSTORE mod = UINT16), matching the InstrModLoadStore::UINT16 path.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vUInt v = dst_reg[0].mode<sfpi::DataLayout::U16>();
        if constexpr (COMP_MODE == SfpuType::equal_zero) {
            vUInt r = 0;
            v_if(v == 0) { r = 1; }
            v_endif;
            dst_reg[0].mode<sfpi::DataLayout::U16>() = r;
        } else {
            vUInt r = 1;
            v_if(v == 0) { r = 0; }
            v_endif;
            dst_reg[0].mode<sfpi::DataLayout::U16>() = r;
        }
        dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_eqz_uint32() {
    // UInt32 values occupy the full dest word; DataLayout::U32 loads/stores them
    // directly (SFPLOAD/SFPSTORE mod = UINT32). eqz/nez are representation-agnostic
    // (only a compare against the all-zero word), so a plain unsigned compare works.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vUInt v = dst_reg[0].mode<sfpi::DataLayout::U32>();
        vUInt r = 0;
        v_if(v == 0) { r = 1; }
        v_endif;
        dst_reg[0].mode<sfpi::DataLayout::U32>() = r;
        dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_nez_uint32() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vUInt v = dst_reg[0].mode<sfpi::DataLayout::U32>();
        vUInt r = 0;
        v_if(v != 0) { r = 1; }
        v_endif;
        dst_reg[0].mode<sfpi::DataLayout::U32>() = r;
        dst_reg++;
    }
}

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
