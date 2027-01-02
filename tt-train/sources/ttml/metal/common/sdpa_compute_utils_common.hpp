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
// See tenstorrent/tt-metal#67164.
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

template <int ITERATIONS, bool is_fp32_dest_acc_en, uint16_t scale_bf16>
inline void mul_then_sfpi_exp() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        val = val * sfpi::sFloat16b(static_cast<uint32_t>(scale_bf16));
        sfpi::vFloat result = ckernel::sfpu::_sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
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
}  // namespace _sdpa_detail

#endif  // TRISC_MATH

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

// Full tile, 8 face groups.
template <uint32_t scaler_fp32, uint32_t scaler_bf16>
inline void sdpa_exp_tile_scaled(uint32_t idst) {
#ifdef ARCH_WORMHOLE
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        _sdpa_detail::mul_then_sfpi_exp</*ITERATIONS*/ 8, DST_ACCUM_MODE, static_cast<uint16_t>(scaler_bf16)>,
        idst,
        VectorMode::RC);
#endif
#elif defined(ARCH_BLACKHOLE)
    sdpa_exp_tile(idst);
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
