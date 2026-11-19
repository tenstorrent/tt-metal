// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "fp32_state_sfpu.hpp"
#include "recipe_config.hpp"
// SFPU exponentials for the FP32-state recipes (BALANCED, ACCURATE); STANDARD and FAST use the
// standard approximate exp.
//
// Correction: c = exp(scale * (m_old - m_new)) with the accurate FP32 exp (calculate_sdpa_exp_correction).
//
// Scores: P = exp(scale * (s - m)) with s - m <= 0, in two steps.
//   1. Grid (init_sdpa_exp_grid, calculate_sdpa_exp_grid_batch): Schraudolph's bit trick.
//        y = round_int16(a * x + b),  a = 1024 * log2(e) * scale,  b = 31699.2734375
//        g = bits_as_fp32(y << 13)
//      The integer y lands in the FP32 exponent and top ten fraction bits, so g = 2^(y/1024 - 127)
//      piecewise linearly: g = 2^(E - 127) * m with m in [1, 2). y < 0 (scale * x < about -21.46) packs
//      as zero through packer ReLU. The bit trick needs x <= 0; it is not a general exp.
//   2. Refinement (calculate_sdpa_exp_refine_loadmacro): the linear mantissa m is replaced by 2^(m - 1)
//      with a polynomial, P = g * p(m), p(m) ~= 2^96 * 2^(m - 1) / m: a cubic for ACCURATE, a minimax
//      quadratic for BALANCED.
//   Overall P ~= K * exp(scale * x) with a constant K ~= 0.970 (the offset in b and the 2^96 scaling do not
//   cancel exactly). K cancels in O / l because P feeds both; P, l or an LSE produced here must not be
//   combined with values from a different exp implementation. Emulating p over m in [1, 2), the relative
//   ripple around K is +-0.35% for BALANCED's quadratic and +-0.10% for ACCURATE's cubic.
// SFPI code exists in the MATH and PACK builds only.
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
// Raw SFPU load/store address modes. Wormhole encodes two bits; its SFPU launcher's base offset selects 4-7.
constexpr uint32_t kSdpaSfpuAddrMod6 = recipe::wormhole ? ADDR_MOD_2 : ADDR_MOD_6;
constexpr uint32_t kSdpaSfpuAddrMod7 = recipe::wormhole ? ADDR_MOD_3 : ADDR_MOD_7;

// Attention sink (recipe::sink): dest tile 0's first column (a row's denominator l) += k * exp(scale * (sink - m)),
// with m in dest tile 1's first column (the maxima the row's P were taken against). k is the score exp's mean factor
// (on average P = k * exp(scale * (s - m)), and l sums P), so the sink weighs like one more key with logit `sink`.
template <uint32_t scale_fp32, uint32_t k_bits>
inline void calculate_sdpa_sink_denominator(uint32_t sink_bits) {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    constexpr float scale = __builtin_bit_cast(float, scale_fp32);
    constexpr float k = __builtin_bit_cast(float, k_bits);
    const sfpi::vFloat sink = Converter::as_float(sink_bits);
#pragma GCC unroll 1
    for (int d = 0; d < 4; ++d) {
        sfpi::vFloat l = sfpi::dst_reg[0];
        sfpi::vFloat m = sfpi::dst_reg[32];
        sfpi::dst_reg[0] = l + k * _sfpu_exp_fp32_accurate_((sink - m) * scale);
        sfpi::dst_reg += 2;
    }
}

// Online-softmax correction, accurate FP32 exp with the full scale.
template <uint32_t scale_fp32>
inline void calculate_sdpa_exp_correction() {
    if constexpr (!recipe::fp32) {
        // The score exp's SFPU programs may leave a DST increment in ADDR_MOD_7. This
        // routine advances dst_reg explicitly; reset before using the SFPI loop.
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    }
    constexpr float scale = __builtin_bit_cast(float, scale_fp32);
    for (int d = 0; d < 4; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = _sfpu_exp_fp32_accurate_(x * scale);
        sfpi::dst_reg += 2;
    }
}

// Nonpositive-logit grid: trade exponent range for 10 fraction bits
// in the fast-exp macro's signed-magnitude INT16 encoding. Values below about
// -21.45 after scaling are zeroed by packer ReLU. This is not a general exp.
template <uint32_t scale_fp32>
inline void init_sdpa_exp_grid() {
    constexpr float a = 1024.0f * 1.4426950408889634f * __builtin_bit_cast(float, scale_fp32);
    constexpr float b = 31.0f * 1024.0f - 4.0f * (32512.0f - 32500.818359375f);
    TTI_SFPLOADI(0, 0xA, Converter::lo16(a));
    TTI_SFPLOADI(0, 0x8, Converter::hi16(a));
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPLOADI(0, 0xA, Converter::lo16(b));
    TTI_SFPLOADI(0, 0x8, Converter::hi16(b));
    TTI_SFPCONFIG(0, 13, 0);
    TTI_SFPLOADI(0, 0xA, 13);
    TTI_SFPLOADI(0, 0x8, 0);
    TTI_SFPCONFIG(0, 14, 0);
}

// Negate a tile. ACCURATE negates the row maximum so the packer's FP32 L1 accumulate computes s - m exactly in
// FP32, separately from the grid MAD (which would otherwise fold the subtraction into a * x + b); the fused chunks
// build their -e0 operand from the zeroed column identity.
inline void calculate_sdpa_negate_max() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    for (int i = 0; i < 32; ++i) {
        sfpi::vFloat maximum = sfpi::dst_reg[0];
        sfpi::vFloat negative = -maximum;
        sfpi::dst_reg[0] = negative;
        sfpi::dst_reg++;
    }
}

template <int iterations>
inline void calculate_sdpa_exp_grid_batch() {
    static_assert(iterations % 4 == 0);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_7);
#pragma GCC unroll 8
    for (int i = 0; i < iterations / 4; ++i) {
        TTI_REPLAY(0, 8, 0, 0);
    }
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPNOP;
    // Restore the ADDR_MOD_7 invariant (no advance) the LLK SFPU ops assume.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
}

inline void init_sdpa_refine_loadmacros() {
    // Slot 0 is unused by the unclamped exp grid. SETEXP reads VC, so its
    // sequence must override VC (not VB) with the loaded register.
    TTI_SFPSETEXP(127, 0, 12, 1);
    TTI_SFPLOADI(0, 0xA, 0x0004);
    TTI_SFPLOADI(0, 0x8, 0x0000);
    TTI_SFPCONFIG(0, 5, 0);
    // Final load/multiply/store: polynomial is in L4/L5. The macro uses the
    // loaded linear grid value as VB and captures its DST address for store.
    TTI_SFPLOADI(0, 0xA, 0x8500);
    TTI_SFPLOADI(0, 0x8, 0x1300);
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, 0xA, 0x8600);
    TTI_SFPLOADI(0, 0x8, 0x1300);
    TTI_SFPCONFIG(0, 7, 0);
}

inline void restore_sdpa_grid_macro_instructions() {
    TTI_SFPMAD(12, 0, 13, 13, 0);
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, 7);
}

template <int iterations, bool accurate>
inline void calculate_sdpa_exp_refine_loadmacro() {
    static_assert(iterations % 2 == 0);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_6);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_7);
    // p(m) by Horner: leading coefficient in L6, the rest in the constant registers L12.. (ACCURATE: cubic,
    // BALANCED: quadratic, two multiply-adds fewer per row pair).
    constexpr float a = accurate ? -8.01081703839006e27f : 1.852119366802e+28f;
    constexpr float b = accurate ? 5.39213985142374e28f : -5.501756027717e+28f;
    constexpr float c = accurate ? -1.05653430577460e29f : 1.154751922200e+29f;
    constexpr uint32_t replay_len = accurate ? 10 : 8;
    TTI_SFPLOADI(6, 0xA, Converter::lo16(a));
    TTI_SFPLOADI(6, 0x8, Converter::hi16(a));
    TTI_SFPLOADI(0, 0xA, Converter::lo16(b));
    TTI_SFPLOADI(0, 0x8, Converter::hi16(b));
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPLOADI(0, 0xA, Converter::lo16(c));
    TTI_SFPLOADI(0, 0x8, Converter::hi16(c));
    TTI_SFPCONFIG(0, 13, 0);
    if constexpr (accurate) {
        constexpr float d = 1.38859037541378e29f;
        TTI_SFPLOADI(0, 0xA, Converter::lo16(d));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(d));
        TTI_SFPCONFIG(0, 14, 0);
    }
    TTI_SFPMUL(4, 0, p_sfpu::LCONST_0, 13, 0);
    TTI_SFPMUL(5, 0, p_sfpu::LCONST_0, 14, 0);
    TTI_REPLAY(8, replay_len, 1, 1);
    TTI_SFPLOADMACRO(6, 0, kSdpaSfpuAddrMod6, 0);
    TTI_SFPLOADMACRO(7, 0, kSdpaSfpuAddrMod6, 2);
    TTI_SFPMAD(2, 6, 12, 4, 0);
    TTI_SFPMAD(3, 6, 12, 5, 0);
    TTI_SFPMAD(2, 4, 13, 4, 0);
    TTI_SFPMAD(3, 5, 13, 5, 0);
    if constexpr (accurate) {
        TTI_SFPMAD(2, 4, 14, 4, 0);
        TTI_SFPMAD(3, 5, 14, 5, 0);
    }
    TTI_SFPLOADMACRO(8, 0, kSdpaSfpuAddrMod6, 0);
    TTI_SFPLOADMACRO(13, 0, kSdpaSfpuAddrMod7, 2);
#pragma GCC unroll 8
    for (int i = 2; i < iterations; i += 2) {
        TTI_REPLAY(8, replay_len, 0, 0);
    }
    // UnitDelayKind is elapsed SFPU instructions, as configured by exp init.
    // Retire the final two scheduled multiplies/stores before reconfiguration.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    // Restore the ADDR_MOD_6 (dest += 2) and ADDR_MOD_7 (no advance) invariants the LLK SFPU ops assume.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
}

}  // namespace ckernel::sfpu
#endif
