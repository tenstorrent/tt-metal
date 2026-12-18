// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Same range reduction, coefficients and evaluation order as attention_exp.
template <int N>
inline void ink_exp5() {
#pragma GCC unroll 8
    for (unsigned i = 0; i < N; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::max(x, -80.f);
        sfpi::vFloat n = x * 1.44269504089f + 12582912.f;
        sfpi::vFloat r = (n - 12582912.f) * (-0.69314718056f) + x;
        sfpi::vFloat p = r * 0.00836915f + 0.04191751f;
        p = p * r + 0.16666505f;
        p = p * r + 0.49998869f;
        p = p * r + 1.f;
        p = p * r + 1.f;
        sfpi::vInt e = sfpi::as<sfpi::vInt>(n);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>((e << 23) + sfpi::as<sfpi::vInt>(p));
        sfpi::dst_reg++;
    }
}
#if defined(INKLING_SFPU_CAST) || defined(INK_STREAM_QK)
// Positive probabilities use the same nearest-even binary16 conversion
// and power-of-two scale as half_store. Put the encoded bits in the high
// word of an FP32 register. All low bits are zero, so the ordinary BF16
// packer transmits that word exactly.
sfpi_inline sfpi::vFloat ink_probability_word(sfpi::vFloat p) {
    using namespace sfpi;
    constexpr unsigned bias = (127 - 15 - 14) << 23;
    vUInt bits = as<vUInt>(p);
#ifdef INK_NATIVE_PACK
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
#if defined(INKLING_SFPU_CAST) || defined(INK_STREAM_QK)
template <unsigned Tile>
inline void ink_accumulate_probability_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_accumulate_probability, (Tile), Tile, VectorMode::C));
}
#endif
}  // namespace ckernel
