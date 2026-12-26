// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"

#ifdef TRISC_MATH
#ifdef ARCH_BLACKHOLE

// With the original version of sdpa_exp_21f_tti, exp(0) = 1.001953125f, which is 0.2% too large.
// When using bf16 accumulation dest register, this is not a problem because the result is rounded to 1.0f
// With float32 accumulation dest register, as in tt-train, the value remains 1.001953125, which is 0.2% too large.
// To solve the issue, we redefined the implementation and set the c0 coefficient to 1.0f exactly.
//
// SDPA's copy of the shared TTI exp, _sfpu_exp_21f_bf16_tti_ (ckernel_sfpu_exp.h), without its scale paths (the
// scale is folded into LREG12 by sdpa_calculate_exponential_face_init). It computes 2^frac as
// c0 + f * (c1 + f * c2), and adds two options:
//  - C0_ONE: use a refit of that polynomial with c0 = 1 exactly (minimax relative error). The shared kernel's c0 is
//    1.001953125 (an fp16 immediate), so exp(0) comes out 0.2% too large; with fp32 DEST nothing rounds that away.
//    For the online softmax's alpha = exp(scale * (old max - new max)) that matters: the max is mostly unchanged,
//    so alpha = exp(0) would grow the running sum and O at every K/V step, and the lse with them. With C0_ONE,
//    exp(0) = 1 and, the polynomial staying below 2, exp(x) <= 1 for every x <= 0. Its relative error is +-0.21%,
//    against +0.20% / -0.16% for the shared coefficients. c1 and c2 are loaded here (c2 into LREG4), so the
//    init's c2 in LREG13 stays the shared one for the other exps.
//  - TRUNC_TF32: clear the low 13 mantissa bits of each result before the store, one SFPAND with the mask in
//    LREG4: the value a matmul reads back from an fp32 CB through SrcA/SrcB, which hold Tf32.
template <int ITERATIONS, bool C0_ONE, bool TRUNC_TF32, bool is_fp32_dest_acc_en>
inline void sdpa_exp_21f_tti() {
    static_assert(!(C0_ONE && TRUNC_TF32), "both use LREG4");
    //   LREG4 = c2 (C0_ONE) or 0xFFFFE000 (TRUNC_TF32), LREG5 = 127.0f, LREG6 = c1, LREG7 = c0,
    //   LREG12 = scale * (1/ln2) and LREG13 = c2 (shared coefficients), both from the init.
    //   Scratch: LREG0..3, as in the shared kernel.
    constexpr uint32_t lreg_c2 = C0_ONE ? p_sfpu::LREG4 : p_sfpu::LREG13;
    if constexpr (C0_ONE) {
        ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, 0x27A8EDE5U);     // c2 = 4.6887293e-15f
        ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG6, 0x33AA7C18U);     // c1 = 7.9388144e-08f
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0x3f80);  // c0 = 1.0f
    } else {
        ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG6, 0x33A85ADAU);     // c1 = 7.839635e-08f (shared)
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);  // c0 = 1.001953125f (shared)
    }
    if constexpr (TRUNC_TF32) {
        ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, 0xFFFFE000U);
    }
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);

    constexpr int BODY_LEN = 15 + (TRUNC_TF32 ? 1 : 0) + (is_fp32_dest_acc_en ? 0 : 1);
    static_assert(
        BODY_LEN <= static_cast<int>(ckernel::math::replay_buf_offset), "the body must fit the SFPU's replay slots");
    ckernel::load_replay_buf<ckernel::Exec>(0 /*start*/, BODY_LEN, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        // xlog2 = x * scale / ln2 + 127, clamped above at 255
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        // integer part (as a float encoding) in LREG0, fractional part as a float in LREG1
        TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
        TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, /* SM32 to FP32, RNE */ 0);
        // 2^frac = c0 + frac * (c1 + frac * c2); the mask zeroes the integer part where xlog2 <= 0
        TTI_SFPMAD(p_sfpu::LREG1, lreg_c2, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, /* SET_VD */ 8);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, /* USE_VB */ 1);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, /* ARG_EXPONENT */ 2);
        if constexpr (TRUNC_TF32) {
            TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        }
        if constexpr (!is_fp32_dest_acc_en) {
            TTI_SFP_STOCH_RND(
                sfpi::SFPSTOCHRND_RND_EVEN,
                0,
                p_sfpu::LCONST_0,
                p_sfpu::LREG0,
                p_sfpu::LREG0,
                sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        }
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
#pragma GCC unroll 8
    for (int i = 1; i < ITERATIONS; i++) {
        TTI_REPLAY(0, BODY_LEN, 0, 0);
    }
}

// Blackhole exp body: exp(x) over ITERATIONS SFPU lanes, the scale pre-folded into LREG12 by
// sdpa_calculate_exponential_face_init.
template <int ITERATIONS, bool TRUNC_TF32, bool is_fp32_dest_acc_en>
void sdpa_calculate_exponential_face() {
    sdpa_exp_21f_tti<ITERATIONS, /* C0_ONE */ false, TRUNC_TF32, is_fp32_dest_acc_en>();
}

// Loads LREG12 = (SCALE_EN ? scale : 1) * (1/ln2), and LREG13 = c2.
template <bool SCALE_EN, uint32_t scaler_fp32 = 0>
inline void sdpa_calculate_exponential_face_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);

    if constexpr (SCALE_EN) {
        // LREG12 = scaler * (1/log(2)) -- compile-time fold.
        // Workaround bug in exp when loading scale into LREG:
        // To bypass the bug, we pre-load the scale and multiply 1/log(2) by
        // the scale in init.
        constexpr float scale_f = __builtin_bit_cast(float, scaler_fp32);
        constexpr float scaled_inv_ln2 = scale_f * 1.4426950408889634F;
        constexpr uint32_t bits = __builtin_bit_cast(uint32_t, scaled_inv_ln2);
        constexpr uint16_t hi = static_cast<uint16_t>((bits >> 16) & 0xFFFFU);
        constexpr uint16_t lo = static_cast<uint16_t>(bits & 0xFFFFU);

        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, hi);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, lo);
    } else {
        // LREG12 = 1/log(2) (0x3FB8AA3B)
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x3fb8);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xaa3b);
    }
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);

    // LREG13 = c2 = 4.791750143340323e-15f (0x27aca418)
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x27ac);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xa418);
    TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);
}

// First-column exp on column 0 only. SFPU does 4 half-face iterations
// (stride-2 access skips column 1), 4× fewer iterations than full-tile.
// The fused scale is carried by LREG12 (= scale*(1/log(2))), preloaded by
// sdpa_exp_tile_init<SCALE_EN=true, scaler_fp32>.
inline void sdpa_calculate_exponential_first_column() {
    constexpr int ITERATIONS_HALF_FACE = 4;

    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 4},
    }
        .set(ADDR_MOD_6);

    sdpa_exp_21f_tti<ITERATIONS_HALF_FACE, /* C0_ONE */ true, /* TRUNC_TF32 */ false, DST_ACCUM_MODE>();

    // ADDR_MOD_6 is the LLK's dest += 2 invariant (set by _llk_math_hw_configure_), which every op that
    // reprograms it restores before returning: the next SFPU op (e.g. binary_max_tile) would step by 4.
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);
}

#endif  // ARCH_BLACKHOLE

#ifdef ARCH_WORMHOLE
// Wormhole scaled exp workaround: pre-multiply by the scaler in sfpi inline,
// then call the sfpi accurate exp path directly, avoiding the TTI variant.
namespace _sdpa_detail {
template <int ITERATIONS, bool is_fp32_dest_acc_en, uint32_t DST_STRIDE = 1>
inline void sfpi_exp() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        if constexpr (DST_STRIDE == 1) {
            sfpi::dst_reg++;
        } else {
            sfpi::dst_reg += DST_STRIDE;
        }
    }
}

// TRUNC_TF32 clears the low 13 mantissa bits of each result: the value a matmul reads back from an fp32 CB as Tf32.
template <int ITERATIONS, bool is_fp32_dest_acc_en, uint16_t scale_bf16, int DST_STRIDE = 1, bool TRUNC_TF32 = false>
inline void mul_then_sfpi_exp() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        val = val * sfpi::sFloat16b(static_cast<uint32_t>(scale_bf16));
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        if constexpr (TRUNC_TF32) {
            sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(result);
            result = sfpi::as<sfpi::vFloat>((bits >> 13) << 13);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg += DST_STRIDE;
    }
}

}  // namespace _sdpa_detail
#endif  // ARCH_WORMHOLE

namespace _sdpa_detail {
// Clears the low 13 mantissa bits of each fp32 value: the value an FPU op reads when it unpacks an fp32 tile
// to SrcA/SrcB, which hold Tf32 (10 mantissa bits) and truncate toward zero.
template <int ITERATIONS>
inline void sfpi_truncate_to_tf32() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt v = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[0]));
        v = (v >> 13) << 13;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(v);
        sfpi::dst_reg++;
    }
}
}  // namespace _sdpa_detail

#endif  // TRISC_MATH

// Rounds a full DST tile the way an FPU op would read it back from an fp32 CB (truncation to Tf32), so a value
// that one pass reads from an fp32 CB through SrcA/SrcB and another keeps in DST is the same in both. Needs no
// init, and keeps the scaled-exp state (BH: LREG12/13) intact.
inline void sdpa_truncate_to_tf32_tile(uint32_t idst) {
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(_sdpa_detail::sfpi_truncate_to_tf32</*ITERATIONS*/ 8>, idst, VectorMode::RC);
#endif  // TRISC_MATH
}

// Full-tile exp (8 SFPU face groups, VectorMode::RC).
// WH uses sfpi accurate exp; BH uses the TTI path configured by sdpa_exp_tile_init.
template <bool TRUNC_TF32 = false>
inline void sdpa_exp_tile(uint32_t idst) {
#ifdef TRISC_MATH
#ifdef ARCH_WORMHOLE
    static_assert(!TRUNC_TF32, "the Wormhole Tf32 truncation is in sdpa_exp_tile_scaled");
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::sfpi_exp</*ITERATIONS*/ 8, DST_ACCUM_MODE>, idst, VectorMode::RC);
#elif defined(ARCH_BLACKHOLE)
    _llk_math_eltwise_unary_sfpu_params_(
        sdpa_calculate_exponential_face</*ITERATIONS*/ 8, TRUNC_TF32, DST_ACCUM_MODE>, idst, VectorMode::RC);
#endif
#endif  // TRISC_MATH
}

// First-column exp (4 half-face SFPU iterations, VectorMode::C).
// Column vectors only have meaningful data in column 0, so 4× fewer iterations.
inline void sdpa_exp_tile_first_column(uint32_t idst) {
#ifdef TRISC_MATH
#ifdef ARCH_WORMHOLE
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::sfpi_exp</*ITERATIONS*/ 4, DST_ACCUM_MODE, /*DST_STRIDE*/ 2>, idst, VectorMode::C);
#elif defined(ARCH_BLACKHOLE)
    _llk_math_eltwise_unary_sfpu_params_(sdpa_calculate_exponential_first_column, idst, VectorMode::C);
#endif
#endif  // TRISC_MATH
}

// Blackhole exp init: configures LREG12 for unscaled or scaled TTI exp.
template <bool approx, bool SCALE_EN, uint32_t scaler_fp32 = 0>
inline void sdpa_exp_tile_init() {
#if defined(TRISC_MATH) && defined(ARCH_BLACKHOLE)
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::exponential>(
        sdpa_calculate_exponential_face_init<SCALE_EN, scaler_fp32>);
#endif
}

// Backward-compatible unscaled init wrapper.
inline void sdpa_exp_tile_init() {
    sdpa_exp_tile_init</*approx*/ false, /*SCALE_EN*/ false>();
}

// Arch-dispatched scaled exp, exp(scale * x): sdpa_exp_tile_scaled_init once, then sdpa_exp_tile_scaled /
// sdpa_exp_tile_first_column_scaled per DST tile. The init's state (BH: the scale in LREG12/13) survives
// the FPU ops and packs of a DST pass, so a helper that runs several exps per pass inits once per call;
// call it again after any other SFPU op's init. ADDR_MOD_6 is not part of that state: it is the LLK's
// dest += 2 invariant, and the first-column exp restores it after stepping by 4.
//   WH: pre-multiplies by the BF16 scale via sfpi then calls accurate exp directly; nothing to init.
//       `scaler_bf16` carries the host-side RNE conversion of `scaler_fp32` (low 16 bits).
//   BH: folds the full FP32 scale into LREG12 at init time — one SFPU op fewer per element.
template <uint32_t scaler_fp32>
inline void sdpa_exp_tile_scaled_init() {
#ifdef ARCH_BLACKHOLE
    sdpa_exp_tile_init</*approx*/ false, /*SCALE_EN*/ true, scaler_fp32>();
#endif
}

// Full tile, 8 face groups. TRUNC_TF32 truncates each result to Tf32 (low 13 mantissa bits cleared), the value a
// matmul reads back from an fp32 CB, at the cost of one more SFPU instruction per row.
template <uint32_t scaler_fp32, uint32_t scaler_bf16, bool TRUNC_TF32 = false>
inline void sdpa_exp_tile_scaled(uint32_t idst) {
#ifdef ARCH_WORMHOLE
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::
            mul_then_sfpi_exp</*ITERATIONS*/ 8, DST_ACCUM_MODE, static_cast<uint16_t>(scaler_bf16), 1, TRUNC_TF32>,
        idst,
        VectorMode::RC);
#endif
#elif defined(ARCH_BLACKHOLE)
    sdpa_exp_tile<TRUNC_TF32>(idst);
#endif
}

// Column 0 only (4 iterations).
template <uint32_t scaler_fp32, uint32_t scaler_bf16>
inline void sdpa_exp_tile_first_column_scaled(uint32_t idst) {
#ifdef ARCH_WORMHOLE
#ifdef TRISC_MATH
    constexpr int ITERATIONS_HALF_FACE = 4;
    constexpr int DST_STRIDE = 2;
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::
            mul_then_sfpi_exp<ITERATIONS_HALF_FACE, DST_ACCUM_MODE, static_cast<uint16_t>(scaler_bf16), DST_STRIDE>,
        idst,
        VectorMode::C);
#endif
#elif defined(ARCH_BLACKHOLE)
    MATH((sdpa_exp_tile_first_column(idst)));
#endif
}
