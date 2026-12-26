// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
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
 * Every mode takes its compare as a lane mask: sfpi::mask() emits SFPGT / SFPLE with
 * instr_mod1 = 8, which write all ones or all zeros to the destination LREG instead of setting the
 * lane flags. The mask is ANDed with the bits of 1.0 and stored once, so a row has one Dest store,
 * no default store and no SFPENCC.
 *
 * SFPGT / SFPLE order their operands as sign-magnitude words (-0 <= +0, a NaN lies beyond the
 * infinity of its sign). The results are IEEE: +-0 equal zero and a NaN of either sign compares
 * false, except in nez.
 *  - eqz / nez: |v| <= 0, |v| > 0.
 *  - gtz: v is in [+tiny, +inf], bits [1, 0x7F800000]. 0 - v as a two's-complement word puts exactly
 *    those in [0x80800000, 0xFFFFFFFF], the words that order at or below -FLT_MIN. +NaN lands in
 *    the negative denormals, +-0 on +-0 and every negative v on a positive word.
 *  - ltz: v is in [-tiny, -inf], bits [0x80000001, 0xFF800000]. The same 0 - v puts exactly those in
 *    [0x00800000, 0x7FFFFFFF], the words that order above the largest positive denormal 0x007FFFFF.
 *    -NaN lands in the positive denormals, +-0 on +-0 and every positive v on a negative word.
 *  - gez / lez: the 1-lanes are two bit intervals (gez: [+0, +inf] plus -0), so two compares:
 *    gez = (-v <= 0) AND (v <= +inf), lez = (v <= 0) AND (-v <= +inf). The first takes both zeros
 *    and the whole half-line, the second drops the NaN of that sign.
 *
 * The store goes through ADDR_MOD_6 (Dest += 2, the Blackhole SFPU invariant), which advances Dest
 * in the SFPSTORE itself. `dst_reg++` would add a TTINCRWC to every row.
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

    constexpr float NEG_FLT_MIN = -std::numeric_limits<float>::min();  // 0x80800000, the largest negative normal
    constexpr float INF = std::numeric_limits<float>::infinity();
    constexpr int MAX_DENORM_BITS = 0x007FFFFF;  // the largest positive denormal

    // Constants, loaded once per call. 0.0 and 1.0 are constant registers and emit nothing.
    const sfpi::vFloat zero = 0.0f;
    const sfpi::vUInt one_bits = sfpi::as<sfpi::vUInt>(sfpi::vFloat(1.0f));
    sfpi::vFloat bound = 0.0f;
    if constexpr (COMP_MODE == SfpuType::greater_than_zero) {
        bound = NEG_FLT_MIN;
    } else if constexpr (COMP_MODE == SfpuType::less_than_zero) {
        bound = sfpi::as<sfpi::vFloat>(sfpi::vInt(MAX_DENORM_BITS));
    } else if constexpr (
        COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero) {
        bound = INF;
    }

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vUInt m;

        if constexpr (COMP_MODE == SfpuType::equal_zero) {
            m = sfpi::mask(sfpi::setsgn(v, 0) <= zero);
        } else if constexpr (COMP_MODE == SfpuType::not_equal_zero) {
            m = sfpi::mask(sfpi::setsgn(v, 0) > zero);
        } else if constexpr (COMP_MODE == SfpuType::greater_than_zero) {
            m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(v)) <= bound);
        } else if constexpr (COMP_MODE == SfpuType::less_than_zero) {
            m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(v)) > bound);
        } else if constexpr (COMP_MODE == SfpuType::greater_than_equal_zero) {
            const sfpi::vFloat neg_v = -v;
            m = sfpi::mask(neg_v <= zero) & sfpi::mask(v <= bound);
        } else {
            const sfpi::vFloat neg_v = -v;
            m = sfpi::mask(v <= zero) & sfpi::mask(neg_v <= bound);
        }

        // All ones or all zeros -> the bits of 1.0 or 0.0.
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(m & one_bits);
    }
}

/**
 * @brief Int32 comparison-to-zero over a tile, written as 1 / 0 Int32.
 *
 * None of the modes needs a predicated select:
 *  - gtz / lez are one compare against zero, taken as a lane mask (all ones or all zeros) and
 *    shifted down to its top bit. The compare orders sign-magnitude words, which agrees with two's
 *    complement on which side of zero a word lies: every word with the sign bit set, INT32_MIN
 *    included, is <= 0.
 *  - ltz is the sign bit shifted down, gez the sign bit of the complement.
 *  - eqz is the leading-zero count shifted down by 5 (the count is 32 only for 0); nez is the sign
 *    bit of (count - 32).
 *
 * The store goes through ADDR_MOD_6 (Dest += 2), as in calculate_comp.
 *
 * @tparam APPROXIMATION_MODE: Unused; kept for dispatcher signature symmetry.
 * @tparam COMP_MODE: One of the six comparison-to-zero SfpuType modes.
 * @tparam ITERATIONS: Number of SFPU iterations (two Dest rows each).
 */
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_int() {
    static_assert(
        COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero ||
            COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero ||
            COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero,
        "calculate_comp_int: COMP_MODE must be one of the six comparison-to-zero SfpuType modes");

    constexpr unsigned SIGN_BIT_SHIFT = 31;  // moves bit 31 to bit 0
    constexpr int LZ_OF_ZERO = 32;           // sfpi::lz of the all-zero word
    constexpr unsigned LOG2_LZ_OF_ZERO = 5;  // moves bit 5 of the count, set only for 32, to bit 0

    const sfpi::vSMag zero = 0;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vUInt r;

        if constexpr (COMP_MODE == SfpuType::greater_than_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(v) > zero)) >> SIGN_BIT_SHIFT;
        } else if constexpr (COMP_MODE == SfpuType::less_than_equal_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(v) <= zero)) >> SIGN_BIT_SHIFT;
        } else if constexpr (COMP_MODE == SfpuType::less_than_zero) {
            r = sfpi::as<sfpi::vUInt>(v) >> SIGN_BIT_SHIFT;
        } else if constexpr (COMP_MODE == SfpuType::greater_than_equal_zero) {
            r = ~sfpi::as<sfpi::vUInt>(v) >> SIGN_BIT_SHIFT;
        } else if constexpr (COMP_MODE == SfpuType::equal_zero) {
            r = sfpi::as<sfpi::vUInt>(sfpi::lz(v)) >> LOG2_LZ_OF_ZERO;
        } else {
            r = sfpi::as<sfpi::vUInt>(sfpi::as<sfpi::vInt>(sfpi::lz(v)) - LZ_OF_ZERO) >> SIGN_BIT_SHIFT;
        }

        sfpi::dst_reg[0].mode(ADDR_MOD_6) = sfpi::as<sfpi::vInt>(r);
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
    static_assert(
        COMP_MODE == SfpuType::unary_eq || COMP_MODE == SfpuType::unary_ne,
        "calculate_comp_unary_int supports only unary_eq and unary_ne");
    // The Int32 Dest word and the host scalar are both two's complement, so v == s is an
    // equality of raw words: lz(v ^ s) is 32 exactly when v ^ s is zero, INT_MIN included (sfpi's
    // default vInt Dest access on Blackhole is DataLayout::I32; spelled out so the intent survives
    // a default change). The 0/1 result needs no predicate, and the store goes through ADDR_MOD_6
    // (Dest += 2, the Blackhole SFPU invariant), as in calculate_comp_int.
    constexpr unsigned SIGN_BIT_SHIFT = 31;  // moves bit 31 to bit 0
    constexpr int LZ_OF_ZERO = 32;           // sfpi::lz of the all-zero word
    constexpr unsigned LOG2_LZ_OF_ZERO = 5;  // moves bit 5 of the count, set only for 32, to bit 0

    const vInt s = scalar;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const vInt v = dst_reg[0].mode<sfpi::DataLayout::I32>();
        const vInt n = lz(v ^ s);
        vUInt r;
        if constexpr (COMP_MODE == SfpuType::unary_eq) {
            r = as<vUInt>(n) >> LOG2_LZ_OF_ZERO;
        } else {
            r = as<vUInt>(n - LZ_OF_ZERO) >> SIGN_BIT_SHIFT;
        }
        dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = as<vInt>(r);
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
