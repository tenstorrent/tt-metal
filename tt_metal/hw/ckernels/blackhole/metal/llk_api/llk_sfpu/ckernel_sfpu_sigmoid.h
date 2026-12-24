// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_sigmoid_appx.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel {
namespace sfpu {

// sigmoid(x) = 1 / (1 + exp(-x)) with the exp's constants supplied by the caller. Each is a float (materialised
// by SFPLOADI where used, exactly as a literal is), an sfpi::vFloat built once before a row loop, or a
// vConstFloatPrgmN: one_ln2 is read by both exp arms, (c0, c1, c2) by the bf16 exp_21f arm and
// (neg_ln2_hi, p0, p1) by the fp32 Juffa arm. Hoisting matters because sfpi (through 7.89.0) never lifts a
// literal out of a loop by itself, so each fp32 literal otherwise costs an SFPLOADI pair per row.
// _sfpu_sigmoid_prgm_ and _sfpu_sigmoid_ below are thin wrappers over this one body.
template <
    bool is_fp32_acc_to_dest_mode,
    typename K,
    typename C0,
    typename C1,
    typename C2,
    typename H,
    typename P0,
    typename P1>
sfpi_inline sfpi::vFloat _sfpu_sigmoid_core_(
    sfpi::vFloat x, K one_ln2, C0 c0, C1 c1, C2 c2, H neg_ln2_hi, P0 p0, P1 p1) {
    sfpi::vFloat exp_neg_x;
    // If fp32 then use higher accuracy exp function
    // Otherwise, use exp_21f (~1 ULP on bfloat16)
    if constexpr (is_fp32_acc_to_dest_mode) {
        exp_neg_x = _sfpu_exp_fp32_accurate_<false /*unsafe*/>(-x, one_ln2, neg_ln2_hi, p0, p1);
    } else {
        exp_neg_x = _sfpu_exp_21f_bf16_<true /*is_fp32_dest_acc_en*/>(-x, one_ln2, c0, c1, c2);
    }

    sfpi::vFloat denominator = 1.0f + exp_neg_x;

    sfpi::vFloat result;
    if constexpr (is_fp32_acc_to_dest_mode) {
        result = sfpu_reciprocal_iter<2 /*max_iter*/>(denominator);
    } else {
        result = sfpu_reciprocal_iter<1 /*max_iter*/>(denominator);
    }

    return result;
}

// Row-loop form: 1/ln2 from vConstFloatPrgm1 (programmed by sigmoid_init<false>, which the caller's init
// must have run), the other exp constants from the caller (see _sfpu_sigmoid_core_).
template <bool is_fp32_acc_to_dest_mode, typename C0, typename C1, typename C2, typename H, typename P0, typename P1>
sfpi_inline sfpi::vFloat _sfpu_sigmoid_prgm_(sfpi::vFloat x, C0 c0, C1 c1, C2 c2, H neg_ln2_hi, P0 p0, P1 p1) {
    return _sfpu_sigmoid_core_<is_fp32_acc_to_dest_mode>(x, sfpi::vConstFloatPrgm1, c0, c1, c2, neg_ln2_hi, p0, p1);
}

// Self-contained form: every constant is a literal, so it needs only sfpu_reciprocal_init's Prgm0 = 2.0f.
// Not yet migrated to the row-loop form: calculate_clamped_silu_glu and the experimental clamped_silu /
// silu_scaled kernels (they need only Prgm0).
template <bool is_fp32_acc_to_dest_mode = true>
sfpi_inline sfpi::vFloat _sfpu_sigmoid_(sfpi::vFloat x) {
    return _sfpu_sigmoid_core_<is_fp32_acc_to_dest_mode>(
        x, EXP_21F_ONE_LN2, EXP_21F_C0, EXP_21F_C1, EXP_21F_C2, EXP_FP32_NEG_LN2_HI, EXP_FP32_P0, EXP_FP32_P1);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_sigmoid() {
    if constexpr (!APPROXIMATION_MODE && is_fp32_dest_acc_en) {
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            // Range reduction (20 insns / 2 rows):
            TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
            TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);

            TTI_SFPSETSGN(1, p_sfpu::LREG1, p_sfpu::LREG1, 1);
            TTI_SFPSETSGN(1, p_sfpu::LREG4, p_sfpu::LREG4, 1);

            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG13, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);

            TTI_SFP_STOCH_RND(
                sfpi::SFPSTOCHRND_RND_NEAREST,
                0,
                p_sfpu::LCONST_0,
                p_sfpu::LREG2,
                p_sfpu::LREG2,
                sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
            TTI_SFP_STOCH_RND(
                sfpi::SFPSTOCHRND_RND_NEAREST,
                0,
                p_sfpu::LCONST_0,
                p_sfpu::LREG5,
                p_sfpu::LREG5,
                sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);

            TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
            TTI_SFPCAST(p_sfpu::LREG5, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);

            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, Converter::as_uint(EXP_FP32_NEG_LN2_HI) & 0xFFFFu);
            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, Converter::as_uint(EXP_FP32_NEG_LN2_HI) >> 16);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG1, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG4, 0);

            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, Converter::as_uint(EXP_FP32_NEG_LN2_LO) & 0xFFFFu);
            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, Converter::as_uint(EXP_FP32_NEG_LN2_LO) >> 16);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG1, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG4, 0);

            TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
            TTI_SFPCAST(p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPCAST_MOD1_INT32_TO_SM32);

            // Horner polynomial (19 insns / 2 rows):
            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_R0_FP16A);
            TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x204B);
            TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG7, p_sfpu::LREG3, 0);

            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, 0x2955);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, Converter::as_uint(EXP_FP32_C3) & 0xFFFFu);
            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, Converter::as_uint(EXP_FP32_C3) >> 16);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

            TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F00);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);

            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG4, 0);

            // Exponent assembly + underflow/NaN guard (16 insns / 2 rows):
            // Row 0
            TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG6, sfpi::SFPEXEXP_MOD1_NODEBIAS);
            TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0xF01 /* -255 */, p_sfpu::LREG6, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPIADD(0xFFF /* -1 */, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
            TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);

            // Row 1
            TTI_SFPEXEXP(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPEXEXP_MOD1_NODEBIAS);
            TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0xF01 /* -255 */, p_sfpu::LREG6, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG3, 0);
            TTI_SFPSETEXP(0, p_sfpu::LREG4, p_sfpu::LREG3, 0);
            TTI_SFPIADD(0xFFF /* -1 */, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);

            // Normalized cubic Newton reciprocal + sign select + store (22 insns / 2 rows):
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LREG6, 0);
            TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LREG7, 0);

            TTI_SFPARECIP(0, p_sfpu::LREG6, p_sfpu::LREG1, sfpi::SFPARECIP_MOD1_RECIP);
            TTI_SFPARECIP(0, p_sfpu::LREG7, p_sfpu::LREG4, sfpi::SFPARECIP_MOD1_RECIP);

            TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, 1);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, 1);

            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG6, 0);
            TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LREG7, 0);

            TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG6, 0);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LREG7, 0);

            TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::LREG1, 0);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LREG4, p_sfpu::LREG4, 0);

            TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
            TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);

            TTI_SFPSETCC(0, p_sfpu::LREG6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
            TTI_SFPENCC(0, 0, 0, 0);
            TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);

            TTI_SFPSETCC(0, p_sfpu::LREG7, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
            TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            TTI_SFPENCC(0, 0, 0, 0);
            TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        }

        if constexpr (ITERATIONS % 2 != 0) {
            sfpi::vFloat val = sfpi::dst_reg[0];
            sfpi::vFloat result = _sfpu_sigmoid_prgm_<true>(val, 0.0f, 0.0f, 0.0f, EXP_FP32_NEG_LN2_HI, EXP_FP32_P0, EXP_FP32_P1);
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    } else if constexpr (!APPROXIMATION_MODE) {
        HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = EXP_21F_C1, c2 = EXP_21F_C2;
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat val = sfpi::dst_reg[0];
            sfpi::vFloat result = _sfpu_sigmoid_prgm_<false>(val, c0, c1, c2, 0.0f, 0.0f, 0.0f);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    } else {
        calculate_sigmoid_appx<ITERATIONS>();
    }
}

// The exact path's init contract for calculate_sigmoid, and for calculate_silu (silu_init forwards here):
//   Prgm0 = 2.0f    (sfpu_reciprocal_init; the Newton step in sfpu_reciprocal_iter and in both arms of calculate_silu)
//   Prgm1 = 1/ln2   (both exps read it; 0x3FB8AA3B)
// Both must survive from this init to the calculate_* call. (clamped_silu_glu_init also forwards here, but
// calculate_clamped_silu_glu uses the literal _sfpu_sigmoid_(x) and reads only Prgm0.)
// Fused kernels (deepseek_prefill fused_swiglu, the MoE gates, minimal_matmul) run one sigmoid/silu init
// before a loop that interleaves other SFPU code; they already keep Prgm0 intact for the reciprocal, and
// nothing they run writes LREG13 = Prgm1.
// Prgm2 is deliberately not part of the contract: the MoE gate topk code writes LREG14 between init and
// sigmoid (see _init_exp_hoisted_prgm_consts_). The approx path programs none of these.
template <bool APPROXIMATION_MODE>
inline void sigmoid_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (!APPROXIMATION_MODE) {
        sfpu_reciprocal_init<false>();
        _init_exp_hoisted_prgm_consts_();
    } else {
        sigmoid_appx_init();
    }
}

}  // namespace sfpu
}  // namespace ckernel
