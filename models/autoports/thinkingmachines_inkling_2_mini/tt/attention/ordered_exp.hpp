// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
#ifdef INK_CONST_EXP8
inline void ink_init_exp8() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 1.44269504089f;
    sfpi::vConstFloatPrgm1 = -0.69314718056f;
    sfpi::vConstFloatPrgm2 = 1.904654299957768e-9f;
}
#endif
sfpi_inline sfpi::vFloat ink_exp_shifted(sfpi::vFloat x) {
    x = sfpi::max(x, -80.f);
#ifdef INK_CONST_EXP8
    sfpi::vFloat n = x * sfpi::vConstFloatPrgm0 + 12582912.f;
    sfpi::vFloat r = (n - 12582912.f) * sfpi::vConstFloatPrgm1 + x;
    r = (n - 12582912.f) * sfpi::vConstFloatPrgm2 + r;
#else
    sfpi::vFloat n = x * 1.44269504089f + 12582912.f;
    sfpi::vFloat r = (n - 12582912.f) * (-0.69314718056f) + x;
#ifdef INK_FLOAT_EXP8
    r = (n - 12582912.f) * 1.904654299957768e-9f + r;
#endif
#endif
#ifdef INK_FLOAT_EXP8
    sfpi::vFloat p = r * (1.f / 40320) + (1.f / 5040);
    p = p * r + (1.f / 720);
    p = p * r + (1.f / 120);
    p = p * r + (1.f / 24);
    p = p * r + (1.f / 6);
    p = p * r + 0.5f;
#else
    sfpi::vFloat p = r * 0.00836915f + 0.04191751f;
    p = p * r + 0.16666505f;
    p = p * r + 0.49998869f;
#endif
    p = p * r + 1.f;
    p = p * r + 1.f;
    sfpi::vInt e = sfpi::as<sfpi::vInt>(n);
    return sfpi::as<sfpi::vFloat>((e << 23) + sfpi::as<sfpi::vInt>(p));
}
// Same range reduction, coefficients and evaluation order as attention_exp.
template <int N>
inline void ink_exp5() {
#pragma GCC unroll 8
    for (unsigned i = 0; i < N; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = ink_exp_shifted(x);
        sfpi::dst_reg++;
    }
}
#if defined(INKLING_SFPU_CAST) || defined(INK_STREAM_QK) || defined(INK_FLOAT_CASTS)
// Positive probabilities use the same nearest-even binary16 conversion
// and power-of-two scale as half_store. Put the encoded bits in the high
// word of an FP32 register. All low bits are zero, so the ordinary BF16
// packer transmits that word exactly.
sfpi_inline sfpi::vFloat ink_probability_word(sfpi::vFloat p) {
    using namespace sfpi;
    constexpr unsigned bias = (127 - 15 - 14) << 23;
    vUInt bits = as<vUInt>(p);
#ifdef INK_FLOAT_CASTS
    // Preserve the signed residual in the low half of each packed
    // word. Splitting at a power of two commutes with the +14 scale.
#ifdef INK_NATIVE_PAIR
    // Bias both magnitudes to the range of positive normal BF16 words
    // and align their three extra fraction bits before native RNE. The
    // inverse bit shifts recover the rounded probability for subtraction.
    vUInt high = as<vUInt>(convert<vFloat16b>(as<vFloat>((bits - bias) << 3), RoundMode::Nearest));
    vUInt rounded = (high >> 3) + bias;
    vFloat diff = p - as<vFloat>(rounded);
    vUInt mag = as<vUInt>(sfpi::abs(diff));
    vUInt low = as<vUInt>(convert<vFloat16b>(as<vFloat>((mag - bias) << 3), RoundMode::Nearest)) >> 16;
#else
    vUInt rounded = (bits + 4095u + ((bits >> 13) & 1u)) & 0xffffe000u;
    vUInt high = (rounded - bias) << 3;
    vFloat diff = p - as<vFloat>(rounded);
    vUInt mag = as<vUInt>(sfpi::abs(diff));
    vUInt low = ((mag + (4095u - bias) + ((mag >> 13) & 1u)) >> 13);
#endif
    v_if(sfpi::abs(diff) < 0x1p-28f) { low = 0u; }
    v_endif;
    low = low | ((as<vUInt>(diff) >> 16) & 0x8000u);
    vUInt pair = high | low;
    v_if(p < 0x1p-28f) { pair = 0u; }
    v_endif;
    return as<vFloat>(pair);
#elif defined(INK_NATIVE_PACK)
    // Scale and bias into the BF16 packer's bit positions before
    // rounding. Normal words span 0x0400..0x7400. Three zero low bits
    // make a BF16 halfway case exactly a binary16 halfway case.
    vUInt word = (bits - bias) << 3;
    v_if(p < 0x1p-28f) { word = 0; }
    v_endif;
    return convert<vFloat16b>(as<vFloat>(word), RoundMode::Nearest);
#else
    vUInt lsb = (bits >> 13) & 1u;
    vUInt word = ((bits + (4095u - bias) + lsb) >> 13) << 16;
    v_if(p < 0x1p-28f) { word = 0; }
    v_endif;
    return as<vFloat>(word);
#endif
}

// VectorMode::C visits faces 0 and 2. Each adjacent face at +8 has
// the next 16 values of the same rows. Keep the 16 independent sums
// in DST[4] until RVV applies its unchanged horizontal reduction.
template <unsigned Tile>
inline void ink_accumulate_probability() {
    constexpr unsigned delta = 32 * (4 - Tile);
#pragma GCC unroll 8
    for (unsigned i = 0; i < 8; ++i) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[8];
        sfpi::vFloat sum = a;
        if constexpr (Tile) {
            sfpi::vFloat prev = sfpi::dst_reg[delta];
            sum = prev + a;
        }
        sfpi::dst_reg[delta] = sum + b;
        sfpi::dst_reg[0] = ink_probability_word(a);
        sfpi::dst_reg[8] = ink_probability_word(b);
        sfpi::dst_reg++;
    }
}
#endif
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
inline void ink_exp5_tile([[maybe_unused]] unsigned tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_exp5, (8), tile, VectorMode::RC));
}
#if defined(INKLING_SFPU_CAST) || defined(INK_STREAM_QK) || defined(INK_FLOAT_CASTS)
template <unsigned Tile>
inline void ink_accumulate_probability_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_accumulate_probability, (Tile), Tile, VectorMode::C));
}
#endif
}  // namespace ckernel
