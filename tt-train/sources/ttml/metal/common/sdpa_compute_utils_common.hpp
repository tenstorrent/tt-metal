// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"

#ifdef TRISC_MATH
#ifdef ARCH_BLACKHOLE

// Blackhole TTI exp body: exp(x) over ITERATIONS SFPU lanes. Scale is either
// absent or pre-folded into LREG12 by sdpa_calculate_exponential_face_init.
template <int ITERATIONS, bool CLAMP_NEGATIVE, bool is_fp32_dest_acc_en>
void sdpa_calculate_exponential_face() {
    ckernel::sfpu::_sfpu_exp_21f_bf16_tti_</*SCALE_EN*/ false, is_fp32_dest_acc_en, CLAMP_NEGATIVE, ITERATIONS>(
        /*unused scale*/ 0);
}

// The body of _sfpu_exp_21f_bf16_tti_ (ckernel_sfpu_exp.h) with FP32 DEST, plus one SFPAND before the store that
// clears the low 13 mantissa bits of each result. That is the value a matmul reads back from an FP32 CB through
// SrcA/SrcB, which hold Tf32. SDPA forward truncates P this way so that the row sum it packs from the same DEST tiles
// adds exactly the weights the P @ V matmul uses. Needs sdpa_calculate_exponential_face_init: LREG12 = scale / ln2 and
// LREG13 = c2. The mask goes in LREG4, which the shared kernel's overload uses for c2.
template <int ITERATIONS>
inline void sdpa_exp_21f_tti_trunc_tf32() {
    //   LREG4 = 0xFFFFE000 (Tf32 mask), LREG5 = 127.0f, LREG6 = c1, LREG7 = c0, LREG12 = scale / ln2, LREG13 = c2.
    //   Scratch: LREG0..3, as in the shared kernel.
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x3f28);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, 0xFFFFE000U);

    constexpr int BODY_LEN = 14;
    static_assert(
        BODY_LEN <= static_cast<int>(ckernel::math::replay_buf_offset), "the body must fit the SFPU's replay slots");
    ckernel::load_replay_buf<ckernel::Exec>(0 /*start*/, BODY_LEN, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        // xlog2 = x * scale / ln2 + 127, clamped above at 255
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        // integer part i = trunc(xlog2) in LREG0, fraction xlog2 - i in LREG1
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_ZERO, 0, 9, p_sfpu::LREG3, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_INT16);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG1, /* SM32 to FP32, RNE */ 0);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, /* NEGATE_VA */ 1);
        // 2^frac = c0 + frac * (c1 + frac * c2); the mask zeroes the integer part where xlog2 <= 0
        TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, /* SET_VD */ 8);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, /* USE_VB */ 1);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
#pragma GCC unroll 8
    for (int i = 1; i < ITERATIONS; i++) {
        TTI_REPLAY(0, BODY_LEN, 0, 0);
    }
}

// Loads LREG12 = (SCALE_EN ? scale : 1) * (1/ln2), and LREG13 = c2 (EXP_21F_C2_FRAC).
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

    // LREG13 = c2 for a fraction in [0, 1), EXP_21F_C2_FRAC, which sdpa_exp_21f_tti_trunc_tf32 reads. The shared
    // kernel's overload for SDPA loads its own copy into LREG4.
    TTI_SFPLOADI(
        p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, ckernel::sfpu::Converter::hi16(ckernel::sfpu::EXP_21F_C2_FRAC));
    TTI_SFPLOADI(
        p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, ckernel::sfpu::Converter::lo16(ckernel::sfpu::EXP_21F_C2_FRAC));
    TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);
}

// exp(x) on one face's even columns, which hold column 0: the replayed FP32 accurate exp body that exp_tile<false>
// runs, over 4 SFPU rows with DEST stepped by 4 (ADDR_MOD_6, the body's store) so that column 1 is skipped. Needs
// exp_tile_init<false>() (LREG12..14) and FP32 DEST.
inline void sdpa_exp_fp32_accurate_first_column() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 4},
    }
        .set(ADDR_MOD_6);

    ckernel::sfpu::_sfpu_exp_fp32_accurate_tti_</*SCALE_EN*/ false, /*ITERATIONS*/ 4>(/*unused scale*/ 0);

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
template <int ITERATIONS, bool is_fp32_dest_acc_en>
inline void sfpi_exp() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// TRUNC_TF32 (FP32 DEST only): clear the low 13 mantissa bits of each result, as sdpa_exp_21f_tti_trunc_tf32 does.
template <int ITERATIONS, bool is_fp32_dest_acc_en, uint16_t scale_bf16, bool TRUNC_TF32 = false>
inline void mul_then_sfpi_exp() {
    static_assert(!TRUNC_TF32 || is_fp32_dest_acc_en, "Tf32 truncation needs FP32 DEST");
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        val = val * sfpi::sFloat16b(static_cast<uint32_t>(scale_bf16));
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        if constexpr (TRUNC_TF32) {
            result = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(result) & sfpi::vInt(-8192));
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

}  // namespace _sdpa_detail
#endif  // ARCH_WORMHOLE

namespace _sdpa_detail {
// exp(scale * x) on one face's even columns (4 SFPU rows, DEST stride 2), which hold column 0: an FP32 multiply by the
// scale, then the accurate exp that exp_tile<false> runs.
template <bool is_fp32_dest_acc_en, uint32_t scaler_fp32>
inline void scaled_exp_accurate_first_column() {
    constexpr float scale = __builtin_bit_cast(float, scaler_fp32);
    for (int d = 0; d < 4; d++) {
        const sfpi::vFloat val = sfpi::dst_reg[0] * scale;
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg += 2;
    }
}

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

// x = trunc_tf32(x) * scale - y, with y in the next DST tile: one pass instead of a truncation, a scalar multiply and
// a subtraction.
template <uint32_t scaler_bits>
inline void sfpi_truncate_scale_sub_next_tile() {
    constexpr float scale = __builtin_bit_cast(float, scaler_bits);
    constexpr uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < 8; d++) {
        sfpi::vUInt v = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[0]));
        v = (v >> 13) << 13;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(v) * scale - sfpi::dst_reg[dst_tile_size_sfpi];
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

// DST[idst] = trunc_tf32(DST[idst]) * scale - DST[idst + 1], over the full tile: raw scores to the exp argument in one
// SFPU pass. The truncation matches what an FPU op reads from an fp32 CB (see sdpa_truncate_to_tf32_tile).
template <uint32_t scaler_bits>
inline void sdpa_truncate_scale_sub_next_tile(uint32_t idst) {
    binop_with_scalar_tile_init();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::sfpi_truncate_scale_sub_next_tile<scaler_bits>, idst, VectorMode::RC);
#endif  // TRISC_MATH
}

// Full-tile exp (8 SFPU face groups, VectorMode::RC).
// WH uses sfpi accurate exp; BH uses the TTI path configured by sdpa_exp_tile_init.
inline void sdpa_exp_tile(uint32_t idst) {
#ifdef TRISC_MATH
#ifdef ARCH_WORMHOLE
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::sfpi_exp</*ITERATIONS*/ 8, DST_ACCUM_MODE>, idst, VectorMode::RC);
#elif defined(ARCH_BLACKHOLE)
    _llk_math_eltwise_unary_sfpu_params_(
        sdpa_calculate_exponential_face<
            /*ITERATIONS*/ 8,
            /*CLAMP_NEGATIVE*/ false,
            DST_ACCUM_MODE>,
        idst,
        VectorMode::RC);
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

// Arch-dispatched scaled exp, exp(scale * x): sdpa_exp_tile_scaled_init once, then sdpa_exp_tile_scaled per DST
// tile. The init's state (BH: the scale in LREG12/13) survives the FPU ops and packs of a DST pass, so a helper that
// runs several exps per pass inits once per call; call it again after any other SFPU op's init.
//   WH: pre-multiplies by the BF16 scale via sfpi then calls accurate exp directly; nothing to init.
//       `scaler_bf16` carries the host-side RNE conversion of `scaler_fp32` (low 16 bits).
//   BH: folds the full FP32 scale into LREG12 at init time — one SFPU op fewer per element.
template <uint32_t scaler_fp32>
inline void sdpa_exp_tile_scaled_init() {
#ifdef ARCH_BLACKHOLE
    sdpa_exp_tile_init</*approx*/ false, /*SCALE_EN*/ true, scaler_fp32>();
#endif
}

// Full tile, 8 face groups. TRUNC_TF32 (FP32 DEST only) truncates each result to Tf32, the value a matmul reads back
// from an FP32 CB.
template <uint32_t scaler_fp32, uint32_t scaler_bf16, bool TRUNC_TF32 = false>
inline void sdpa_exp_tile_scaled(uint32_t idst) {
#ifdef ARCH_WORMHOLE
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::
            mul_then_sfpi_exp</*ITERATIONS*/ 8, DST_ACCUM_MODE, static_cast<uint16_t>(scaler_bf16), TRUNC_TF32>,
        idst,
        VectorMode::RC);
#endif
#elif defined(ARCH_BLACKHOLE)
    if constexpr (TRUNC_TF32) {
        static_assert(DST_ACCUM_MODE, "Tf32 truncation needs FP32 DEST");
#ifdef TRISC_MATH
        _llk_math_eltwise_unary_sfpu_params_(sdpa_exp_21f_tti_trunc_tf32</*ITERATIONS*/ 8>, idst, VectorMode::RC);
#endif
    } else {
        sdpa_exp_tile(idst);
    }
#endif
}

// exp(scale * x) on column 0 of a tile, the left faces (VectorMode::C): the FP32 scale multiply and the accurate exp,
// as mul_unary_tile + exp_tile<false> compute them. Needs exp_tile_init<false>() first, which also serves the
// multiply.
//   BH, FP32 DEST: mul_unary_tile on the left faces, then the replayed exp body on their even columns (a quarter of a
//       full-tile exp's SFPU vectors), bit-identical to the sfpi form below.
//   Otherwise (WH, BF16 DEST, DISABLE_SFPLOADMACRO): the sfpi multiply and exp in one pass over the even columns.
template <uint32_t scaler_fp32>
inline void sdpa_exp_tile_first_column_scaled(uint32_t idst) {
#ifdef TRISC_MATH
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (DST_ACCUM_MODE) {
        mul_unary_tile(idst, scaler_fp32, VectorMode::C);
        _llk_math_eltwise_unary_sfpu_params_(sdpa_exp_fp32_accurate_first_column, idst, VectorMode::C);
        return;
    }
#endif
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::scaled_exp_accurate_first_column<DST_ACCUM_MODE, scaler_fp32>, idst, VectorMode::C);
#endif
}
