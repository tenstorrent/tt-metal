// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
// clang-format off: sfpi_inline must be defined before ckernel_sfpu_polyval.h
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "ckernel_sfpu_polyval.h"
// clang-format on
#include "ckernel_sfpu_recip.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "llk_assert.h"

namespace ckernel {
namespace sfpu {
/*
 * _float_to_int32_positive_ use branch to handle special cases
 * With exp21f function, some of these cases never happen (e.g. negative exponent, overflow)
 * This allow for a branch free (and much smaller algorithm) to compute integer value
 *
 * The constraint on `val` is: 0 <= val < 128.0f
 * Note: Unlike _float_to_int32_positive, this function assumes that
 * value has been been divided by 2^23. Output value will be scaled by 2^23 compared to 'val'.
 * If that was not the case, we would have had to shift by `exp - 23` instead of `exp`
 * This saves 1 SFPADDI instruction.
 */
sfpi_inline sfpi::vInt _float_to_int32_for_exp_21f_(sfpi::vFloat val) {
    sfpi::vInt exp = sfpi::exexp(val);
    sfpi::vInt man =
        sfpi::exman(val, sfpi::MantissaMode::ImplicitOne);  // get mantissa with implicit bit (man in [1; 2])
    man = sfpi::shft(man, exp, sfpi::ShiftMode::Logical);
    return man;
}

/*
 * Unsafe core of BF16 21f exp: skips the xlog2 clamp present in
 * _sfpu_exp_21f_bf16_. The caller MUST ensure `val * (1/ln2) + 127`
 * stays in [0, 256) (roughly val ∈ [-88.0, 88.7]) — otherwise the
 * implicit float→int conversion in _float_to_int32_for_exp_21f_ can
 * wrap and produce garbage.
 *
 * Use this variant when the caller has already clamped its input (e.g. i1's
 * asymptotic path operates on |x| ∈ [10, 88.5]).
 *
 * The overload taking c0, c1 and c2 is for a caller that evaluates it once per element
 * (e.g. logaddexp): it can load the fractional-part coefficients once, before its loop.
 * Each is a full fp32 value, two SFPLOADIs, which the one-argument form reloads on every
 * call. Pass EXP_21F_BF16_C0..C2, each as a float or as a vFloat already holding it: like
 * PolynomialEvaluator::eval, the overload takes either, so the one-argument form, which
 * passes floats, compiles exactly as it did before.
 *
 * @param val The input value, must be in the safe range described above.
 * @return sfpi::vFloat Result of exp(val), 21-bit accuracy (~3 FP32 ULP).
 */
constexpr float EXP_21F_BF16_C0 = 1.0017248f;
constexpr float EXP_21F_BF16_C1 = 7.839635491371155e-08f;
constexpr float EXP_21F_BF16_C2 = 4.791750143340323e-15f;

template <bool is_fp32_dest_acc_en, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_unsafe_(sfpi::vFloat val, C0 c0, C1 c1, C2 c2) {
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    sfpi::vFloat xlog2 = (val * ONE_LN2 + 127.f);

    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));

    sfpi::vInt exponential_part =
        sfpi::exexp(z, sfpi::ExponentMode::Biased);  // Extract exponent ( = 2**(integer part of val/ln2))
    sfpi::vMag fractional_part = sfpi::exman(z);     // Extract mantissa ( = leftover part, in [0; 1])

    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);

    // To refine approximation of 2**(x_f), we use an approximation of 2**x on [0; 2^23]
    // This uses a 2nd degree polynomial adjustment of the fractional part
    frac = PolynomialEvaluator::eval(frac, c0, c1, c2);

    // Recombined exponent and mantissa: this is equivalent to 2**(x_i) * 2**(x_f)
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);

    if constexpr (!is_fp32_dest_acc_en) {
        // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it.
        // This can reduce accuracy: for instance, 9**2 = 80.8 gets round to 80.5
        // rather than 81 (which would have been correct).
        // To avoid this issue, we explicitly convert to bfloat16 using round-to-nearest.
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    }

    return y;
}

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_unsafe_(sfpi::vFloat val) {
    return _sfpu_exp_21f_bf16_unsafe_<is_fp32_dest_acc_en>(val, EXP_21F_BF16_C0, EXP_21F_BF16_C1, EXP_21F_BF16_C2);
}

// exp_21f constants. The one-argument _sfpu_exp_21f_bf16_(val) materialises them per call; callers that
// evaluate exp inside a row loop pass them in through the five-argument overload instead, built once before
// the loop (sfpi (through 7.89.0) never hoists an SFPLOADI literal out of a loop on its own, so each fp32 literal
// otherwise costs an SFPLOADI pair per row). Same values either way: the two forms are bit-identical.
constexpr float EXP_21F_ONE_LN2 = 1.4426950216293334961f;  // 0x3FB8AA3B
constexpr float EXP_21F_C0 = EXP_21F_BF16_C0;
constexpr float EXP_21F_C1 = EXP_21F_BF16_C1;
constexpr float EXP_21F_C2 = EXP_21F_BF16_C2;
// EXP_21F_C2 for a fraction in [0, 1) instead of a 23-bit mantissa integer, as _sfpu_exp_21f_bf16_tti_ reads it.
constexpr float EXP_21F_C2_FRAC = EXP_21F_C2 * 70368744177664.0f;  // * 2^46

// A loop constant a kernel keeps in an LReg when COND, and a plain float otherwise. Kernels whose arms
// (bf16 / fp32 dest) hoist different constants declare all of them before the loop with the arm's condition,
// so the arm that never reads one pays nothing: a float is folded away, an sfpi::vFloat is an SFPLOADI pair
// per call. Each kernel hoists only what fits beside its live data -- one LReg too
// many is a compile error ("there are too few lregs to hold live values"), never a slowdown. Declare these non-const: a const vFloat
// that lives across a partially unrolled loop makes sfpi (through 7.89.0) try to spill it ("cannot write SFPU
// object to memory").
// See tenstorrent/tt-metal#67144.
template <bool COND>
using HoistedIf = std::conditional_t<COND, sfpi::vFloat, float>;

// Programs vConstFloatPrgm1 = 1/ln2 for the hoisted-constant exp callers (sigmoid, silu, mish), which read
// it on every row. 1/ln2 is the same fp32 (0x3FB8AA3B) as the Juffa fp32 exp's log2(e),
// so one register serves a kernel's bf16 and fp32 arms. Prgm0 is left alone (sfpu_reciprocal_init's 2.0f,
// which those kernels' Newton step needs), and Prgm2 deliberately so: fused kernels run sigmoid/silu with
// one init before a loop that interleaves other SFPU code, and the MoE gate kernels
// (ckernel_sfpu_generalized_moe_gate_topk_single_face.h, ckernel_sfpu_generic_moe_gate_topk.h) write
// LREG14 = Prgm2 there. So the contract those kernels already keep for Prgm0 extends to Prgm1 only.
inline void _init_exp_hoisted_prgm_consts_() { sfpi::vConstFloatPrgm1 = EXP_21F_ONE_LN2; }

/*
 * This function implements the exponential function using a polynomial approximation algorithm
 * based on "Simple Multiple Precision Algorithms for Exponential Functions [Tips & Tricks]"
 * by Moroz et al. 2022 (https://doi.org/10.1109/MSP.2022.3157460).
 * More specifically, it is the implementation of the `exp_21f` algorithm described in Section 5
 *
 * This overload takes the four constants from the caller (see EXP_21F_* above). Each may be a float
 * (materialised by SFPLOADI where it is used, exactly as a literal would be) or an sfpi::vFloat /
 * vConstFloatPrgmN the caller holds across its row loop. The arithmetic is identical either way; only the
 * source of the constants differs. The constants are template-typed rather than plain sfpi::vFloat on
 * purpose: a vFloat parameter is built before the call and stays live through the body, which reorders
 * the SFPLOADIs of the non-hoisting callers (their codegen would no longer be identical) and costs an
 * LReg per constant for the whole body.
 *
 * @param val     The input value (sfpi::vFloat vector), can be any floating point number
 * @param one_ln2 1/ln(2) (EXP_21F_ONE_LN2)
 * @param c0      Constant term of the 2**x_f refinement polynomial (EXP_21F_C0)
 * @param c1      Linear coefficient of that polynomial (EXP_21F_C1)
 * @param c2      Quadratic coefficient of that polynomial (EXP_21F_C2)
 *
 * @return sfpi::vFloat Result of exp(val)
 *
 * @see Moroz et al. 2022 - "Simple Multiple Precision Algorithms for Exponential Functions"
 *      ( https://doi.org/10.1109/MSP.2022.3157460 )
 */
template <bool is_fp32_dest_acc_en, typename K, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_(sfpi::vFloat val, K one_ln2, C0 c0, C1 c1, C2 c2) {
    // This function computes exp(x) by leveraging mathematic properties of exp(x):
    // That is, exp(x) = 2**(x / ln2) = 2**(x_i) * 2**(x_f) where
    // - z_i = trunc(x / ln2) (integer part)
    // - z_f = x/ln2 - trunc(x/ln2) (fractional part)
    //
    // The paper relies on the following formula (c.f. Section 2 and 3 of paper):
    // z = (bias + x * factor * N_m); where:
    // factor = log(2) * 2^23
    // bias = 127 * 2^23
    // Fundamentally, the formula in the paper computes
    // z = val * log(2) * 2^23 + 127 * 2^23
    // This formula prepares for the computation of exp(x) = 2^(x/log(2))
    //
    // In our case, we will let the multiplication by 2^23 be done implicitly in _float_to_int32_exp21f_ function
    sfpi::vFloat xlog2 = (val * one_ln2 + 127.f);

    // Intermediary values can overflow in xlog2 is outside of [0, 256[ which leads to invalid results instead of 0
    // (when input < -88.5) and +inf (when input > 88.5)
    // To avoid this, we clamp xlog2 to [0, 255]
    // (thresholds values are rounded to bf16, as it does not change result but only requires one SFPLOADI vs. two)
    xlog2 = sfpi::clamp(xlog2, 0.0f, 255.0f);

    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));

    sfpi::vInt exponential_part =
        exexp(z, sfpi::ExponentMode::Biased);     // Extract exponent ( = 2**(integer part of val/ln2))
    sfpi::vMag fractional_part = sfpi::exman(z);  // Extract mantissa ( = leftover part, in [0; 1])

    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);

    // To refine approximation of 2**(x_f), we use an approximation of 2**x on [0; 2^23]
    // This uses a 2nd degree polynomial adjustment of the fractional part
    frac = PolynomialEvaluator::eval(frac, c0, c1, c2);

    // Recombined exponent and mantissa: this is equivalent to 2**(x_i) * 2**(x_f)
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);

    if constexpr (!is_fp32_dest_acc_en) {
        // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it.
        // This can reduce accuracy: for instance, 9**2 = 80.8 gets round to 80.5
        // rather than 81 (which would have been correct).
        // To avoid this issue, we explicitly convert to bfloat16 using round-to-nearest.
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    }

    return y;
}

// exp_21f with every constant a literal; see the five-argument overload above.
// @param val The input value (sfpi::vFloat vector), can be any floating point number
// @return sfpi::vFloat Result of exp(val)
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_(sfpi::vFloat val) {
    return _sfpu_exp_21f_bf16_<is_fp32_dest_acc_en>(val, EXP_21F_ONE_LN2, EXP_21F_C0, EXP_21F_C1, EXP_21F_C2);
}

// Like the unsafe overload, accepts EXP_21F_BF16_C0..C2 as floats or preloaded vFloats with 1/ln2 a
// literal. A fused caller can retain the coefficients across its loop without changing the clamp.
template <bool is_fp32_dest_acc_en, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_(sfpi::vFloat val, C0 c0, C1 c1, C2 c2) {
    return _sfpu_exp_21f_bf16_<is_fp32_dest_acc_en>(val, EXP_21F_ONE_LN2, c0, c1, c2);
}

// Row-loop form of _sfpu_exp_21f_bf16_: 1/ln2 from vConstFloatPrgm1 (the kernel's init must have run
// _init_exp_hoisted_prgm_consts_()), c0..c2 from the caller -- each an sfpi::vFloat built once before the
// loop, or a float literal where the caller's LRegs are all spoken for.
template <bool is_fp32_dest_acc_en, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_prgm_(sfpi::vFloat val, C0 c0, C1 c1, C2 c2) {
    return _sfpu_exp_21f_bf16_<is_fp32_dest_acc_en>(val, sfpi::vConstFloatPrgm1, c0, c1, c2);
}

/*
 * Implementation of _sfpu_exp_21f_bf16_ (same algorithm) with TTI intrinsics
 * This implementation is faster, and give comparable accuracy as _sfpu_exp_21f_bf16_
 * (~< 1 ULP).
 *
 * Requires exp_init<false, 0, false, true>() to have been called to load:
 *   - LREG12 = 1/ln2 (sfpi::vConstFloatPrgm0)
 *   - LREG13 = c2    (sfpi::vConstFloatPrgm1)  — poly coeff EXP_21F_C2_FRAC
 *
 * A caller with its own init uses the overload below, which needs only LREG12. SCALE_FP32 has no default so that a
 * call without it selects that overload.
 *
 * @tparam LREG_C2: Register holding EXP_21F_C2_FRAC. LREG4 is free unless it holds an fp32 scale.
 */
template <
    bool SCALE_EN,
    bool is_fp32_dest_acc_en,
    bool CLAMP_NEGATIVE,
    int ITERATIONS,
    bool SCALE_FP32,
    std::uint32_t LREG_C2 = p_sfpu::LREG13>
inline void _sfpu_exp_21f_bf16_tti_(const std::uint32_t exp_base_scale_factor) {
    static_assert(LREG_C2 != p_sfpu::LREG4 || !(SCALE_EN && SCALE_FP32), "LREG4 holds the fp32 scale");

    // Iteration-invariant constants. Loaded once before the loop.
    //
    //   LREG4 = exp_base_scale_factor       (fp32 input scale; SCALE_EN && SCALE_FP32 only)
    //   LREG5 = 127.0f                      (bias term in z = x/ln2 + 127)
    //   LREG6 = 0.65763629f                 (poly coeff c1, EXP_21F_C1 * 2^23)
    //   LREG7 = 1.0017248f                  (poly coeff c0)
    //   LREG12 = 1/ln2                      (programmable, set in init)
    //   LREG_C2 = 0.33718944f               (poly coeff c2, EXP_21F_C2_FRAC; set by the caller or the init)
    //
    // In-loop scratch:
    //   LREG0 = val → integer-part work
    //   LREG1 = 255 (loaded inside loop) → frac (float) → poly result
    //   LREG2 = poly accumulator
    //   LREG3 = xlog2 (preserved through int-part work) → mask
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);

    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x3f28);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);

    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);

    if constexpr (SCALE_EN && SCALE_FP32) {
        _sfpu_load_imm32_(p_sfpu::LREG4, exp_base_scale_factor);
    }

    // Number of instructions in one iteration of the loop body. MUST match
    // exactly the count of TTI_ instructions the recorded lambda emits, or
    // the replay buffer will misalign.
    //
    //   Base body:                                                13
    //     SFPLOAD, SFPMAD, SFPLOADI(255), SFPSWAP,
    //     SFPSTOCHRND, SFPCAST, SFPADD, SFPGT mask,
    //     SFPMAD poly1, SFPAND, SFPMAD poly2,
    //     SFPSETEXP, SFPSTORE.
    //   + SCALE_EN ? 1 : 0                  (SFPMUL or SFPMULI scale)
    //   + is_fp32_dest_acc_en ? 0 : 1       (SFP_STOCH_RND fp32→bf16)
    constexpr int BODY_LEN = 13 + (SCALE_EN ? 1 : 0) + (is_fp32_dest_acc_en ? 0 : 1);

    // Replay slots [0, replay_buf_offset) are the SFPU's; matmul records its MVMUL sequence in the slots above.
    static_assert(
        BODY_LEN <= static_cast<int>(ckernel::math::replay_buf_offset),
        "the recorded body must stay inside the SFPU's replay slots");

    // Record the loop body into replay buffer slot 0 the first
    // time through. Subsequent iterations replay the recorded sequence, which
    // shrinks the unrolled kernel binary from ~ITERATIONS*BODY_LEN
    // instructions down to BODY_LEN + (ITERATIONS - 1).
    //
    // Per-element runtime is unchanged: the recorded instructions execute
    // exactly as if they had been issued inline, and dst_reg is advanced
    // by ADDR_MOD_6 inside the body so each replay walks to the next
    // element correctly.
    //
    // Callers that mix this function with other replay-buffer clients should
    // not rely on slots [0, BODY_LEN) surviving the call.
    //
    // The record goes through load_replay_buf, which brackets it with
    // disable_gathering()/enable_gathering() when ENABLE_GATHERING is defined
    // and compiles to the bare record otherwise.
    load_replay_buf<Exec>(0 /*start*/, BODY_LEN, [exp_base_scale_factor] {
        // val = sfpi::dst_reg[0]
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);

        if constexpr (SCALE_EN && SCALE_FP32) {
            // val *= scale, the fp32 scale held in LREG4.
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        } else if constexpr (SCALE_EN) {
            // val *= scale, the bf16 scale as the SFPMULI immediate (TT_: it may be a runtime value).
            TT_SFPMULI(static_cast<std::uint16_t>(exp_base_scale_factor), p_sfpu::LREG0, 0);
        }

        // xlog2 = val * (1/ln2) + 127.0f, into LREG3 (preserved past int-part work).
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0);

        // LREG1 = 255.0f. Slots into the SFPMAD's 2-cycle latency window.
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);

        // Upper clamp. SFPSWAP (mode VEC_MIN_MAX = "max into lreg_dest"):
        //   LREG1 = max(255, xlog2), LREG3 = min(255, xlog2).
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

        // _silu_exp2_ split:
        // i = trunc(xlog2) as int16 in LREG0
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_ZERO,
            0,
            9,
            p_sfpu::LREG3,
            p_sfpu::LREG0,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_INT16);

        // float(i) in LREG1
        constexpr unsigned SFPCAST_MOD1_SM32_TO_FP32_RNE = 0;
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG1, SFPCAST_MOD1_SM32_TO_FP32_RNE);

        // frac = xlog2 - float(i) in LREG1. SFPADD is 2-cycle latency; SFPGT below hides its latency shadow.
        constexpr std::uint32_t SFPADD_MOD1_NEGATE_VA = 1;
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, SFPADD_MOD1_NEGATE_VA);

        // Negative-input handling: mask with SFPGT (xlog2 > 0) into LREG3, hiding in SFPADD's latency shadow.
        constexpr unsigned SFPGT_MOD1_SET_VD = 8;
        TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, SFPGT_MOD1_SET_VD);

        // Polynomial refinement of 2^x_f on [0, 1] in Horner form:
        //   frac = c0 + frac * (c1 + frac * c2)
        //        = 1.0017248 + frac * (0.65763629 + frac * 0.33718944)
        TTI_SFPMAD(p_sfpu::LREG1, LREG_C2, p_sfpu::LREG6, p_sfpu::LREG2, 0);

        // Apply the mask to the integer part *before* SETEXP: for lanes with
        // xlog2 <= 0 the mask is 0, zeroing the int_part.
        constexpr unsigned SFPAND_MOD1_USE_VB = 1;
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, SFPAND_MOD1_USE_VB);

        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);

        // y = setexp(frac, masked_int_part) — recombine 2^x_i * 2^x_f.
        // Mod1=0: new exponent bits come from low 8 bits of existing integer LREG0.
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);

        if constexpr (!is_fp32_dest_acc_en) {
            // Round float32 -> bfloat16 using round-to-nearest before
            // SFPSTORE truncates. Avoids ULP loss on values like 9*9 = 80.8.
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
    for (std::uint32_t i = 1; i < ITERATIONS; i++) {
        // Replay the recorded body for the remaining ITERATIONS - 1 elements.
        // Each replay is one REPLAY-equivalent issue; the body executes as
        // if it had been issued inline, dst_reg advancing via ADDR_MOD_6.
        TTI_REPLAY(0, BODY_LEN, 0, 0);
    }
}

// The same body for callers that program LREG12 themselves (tt-train's SDPA folds its scale into it). It loads c2 into
// LREG4, two instructions per call, so it does not depend on what their init leaves in LREG13.
template <bool SCALE_EN, bool is_fp32_dest_acc_en, bool CLAMP_NEGATIVE, int ITERATIONS>
inline void _sfpu_exp_21f_bf16_tti_(const std::uint32_t exp_base_scale_factor) {
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, Converter::lo16(EXP_21F_C2_FRAC));
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, Converter::hi16(EXP_21F_C2_FRAC));
    _sfpu_exp_21f_bf16_tti_<
        SCALE_EN,
        is_fp32_dest_acc_en,
        CLAMP_NEGATIVE,
        ITERATIONS,
        /*SCALE_FP32=*/false,
        p_sfpu::LREG4>(exp_base_scale_factor);
}

// Utility function to round a float to a 32-bit integer while also calculating the
// integer part of the rounded value
sfpi_inline sfpi::vFloat _sfpu_round_to_nearest_int32_(sfpi::vFloat z, sfpi::vInt& k_int) {
    // From Hacker's Delight: round-to-nearest method
    // float -> int32 (round to nearest even): n = (x + float(c231)) - int32(c231)
    // round-to-nearest: n = (x + float(c231)) - float(c231)
    // where c231 = 0x4B400000 (2^23 + 2^22)
    const sfpi::vFloat c231 = Converter::as_float(0x4B400000U);  // 2^23 + 2^22

    sfpi::vFloat tmp = z + c231;
    sfpi::vFloat k = tmp - c231;
    k_int = sfpi::as<sfpi::vInt>(tmp) - sfpi::as<sfpi::vInt>(c231);

    return k;
}

/*
 * The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
 *
 * Copyright (c) 2015-2021, Norbert Juffa
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// Juffa exp constants that the hoisted-constant overload below takes from its caller (see EXP_21F_*
// for the rationale). LOG2E is the same fp32 as EXP_21F_ONE_LN2, so one Prgm register can serve both exps.
constexpr float EXP_FP32_LOG2E = EXP_21F_ONE_LN2;  // log2(e) == 1/ln(2), 0x3FB8AA3B
constexpr float EXP_FP32_NEG_LN2_HI = -6.93145752e-1f;
constexpr float EXP_FP32_P0 = 1.37805939e-3f;
constexpr float EXP_FP32_P1 = 8.37312452e-3f;  // 0x1.125edcp-7

// Non-finite behaviour of the guarded base-e form (unsafe = false, base_two = false), measured on
// Blackhole silicon:
//   +-NaN (either sign, quiet or signalling) -> NaN    +Inf -> +Inf    -Inf -> +0
// unsafe = true drops both guards and preserves none of this.
//
// base_two = true computes 2^a instead of e^a. The reduction is then exact: j = round(a) and
// a - j are both representable, so the only rounding before the polynomial is one multiply by
// ln 2 on |a - j| <= 1/2. Passing a * ln2 to the base-e form instead rounds the argument,
// and that relative error grows into the result in proportion to |a| (tens of ULP near 2^-126).
//
// This overload takes log2(e), -ln2_hi and the two leading polynomial coefficients from the caller, each
// either a float (materialised where used, as a literal is) or a vFloat / vConstFloatPrgmN held across a
// row loop. They are template-typed rather than plain sfpi::vFloat for the reason given at
// _sfpu_exp_21f_bf16_, and here it bit: vFloat parameters stay live through the body, which pushed
// tanhshrink's fp32 path (this exp inside its large-|x| branch, with x, |x| and the result live) past the
// eight LRegs ("too few lregs"). The base_two form reads neither log2(e) nor -ln2_hi.
// _sfpu_exp_fp32_accurate_(a) below passes the literals and is what everything not hoisting reads.
template <bool unsafe = false, bool base_two = false, typename K, typename H, typename P0, typename P1>
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_(sfpi::vFloat a, K log2e, H neg_ln2_hi, P0 p0, P1 p1) {
    sfpi::vInt i, e;
    sfpi::vFloat f, r, j, y;
    sfpi::vSMag16 sm;

    if constexpr (base_two) {
        // j = round(a), f = (a - j) * ln2
        r = p0;
        sm = sfpi::convert<sfpi::vSMag16>(a, sfpi::RoundMode::Nearest);
        j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
        f = (a - j) * 6.93147182e-1f;
    } else {
        // j = round(a / ln2)
        // interleaved with first coefficient of polynomial
        j = log2e * a;
        r = p0;
        sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
        j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);

        // f = a - i*j (two-part cody-waite)
        f = j * neg_ln2_hi + a;
        f = j * -1.42860677e-6f + f;
    }

    // approximate r = exp(f) on [-ln2/2, ln2/2]
    // interleaved with conversion of i from sign-mag to two's complement via abs and copysgn
    r = r * f + p1;
    r = r * f + 4.16695364e-2f;  // 0x1.555b5ap-5
    r = r * f + 1.66664720e-1f;  // 0x1.555450p-3
    r = r * f + 4.99999851e-1f;  // 0x1.fffff6p-2
    i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
    y = r * f + 1.0f;
    i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
    r = y * f + 1.0f;

    if constexpr (unsafe) {
        // y = 2**i * r
        e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
        y = sfpi::setexp(r, e);
    } else {
        // overflow: y = infinity or NaN
        y *= std::numeric_limits<float>::infinity();

        e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
        v_if(sfpi::nearby(e < 255)) {
            // y = 2**i * r
            y = sfpi::setexp(r, e);

            v_if(sfpi::nearby(e < 1)) {
                // underflow, including subnormals
                y = 0.0f;
            }
            v_endif;
        }
        v_endif;
    }

    return y;
}

template <bool unsafe = false, bool base_two = false>
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_(sfpi::vFloat a) {
    return _sfpu_exp_fp32_accurate_<unsafe, base_two>(a, EXP_FP32_LOG2E, EXP_FP32_NEG_LN2_HI, EXP_FP32_P0, EXP_FP32_P1);
}

// Row-loop form of _sfpu_exp_fp32_accurate_: log2(e) from vConstFloatPrgm1 -- the same register and bit
// pattern as exp_21f's 1/ln2, so one _init_exp_hoisted_prgm_consts_() serves a kernel's bf16 and fp32 arms --
// and -ln2_hi, p0, p1 from the caller (sfpi::vFloat built before the loop, or a float literal).
template <bool unsafe, typename H, typename P0, typename P1>
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_prgm_(sfpi::vFloat a, H neg_ln2_hi, P0 p0, P1 p1) {
    return _sfpu_exp_fp32_accurate_<unsafe>(a, sfpi::vConstFloatPrgm1, neg_ln2_hi, p0, p1);
}

sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_unsafe_(sfpi::vFloat x) { return _sfpu_exp_fp32_accurate_<true>(x); }

// 2^x with the overflow/underflow guards of the base-e form, for x that is not NaN. The base-e
// form multiplies by log2(e) before rounding, which canonicalizes NaN to +NaN; here x is rounded
// directly, so -NaN saturates the rounding to -32767 and the underflow arm returns +0. The only
// caller, logaddexp2, zeroes NaN gaps first. Other |x| >= 32768 saturate the same way and get the
// guards' +Inf / +0, which is the exact result in either direction.
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_base2_(sfpi::vFloat x) {
    return _sfpu_exp_fp32_accurate_</*unsafe=*/false, /*base_two=*/true>(x);
}

// The constants of _sfpu_exp_fp32_accurate_<false> as _sfpu_exp_fp32_accurate_tti_ holds them. 1/ln2, the high
// part of -ln2 and the first two polynomial coefficients are the hoisted EXP_FP32_LOG2E, EXP_FP32_NEG_LN2_HI,
// EXP_FP32_P0 and EXP_FP32_P1 above (P0 as the fp16 immediate below); the rest are only here. LREG12..14
// (LOG2E, NEG_LN2_HI, NEG_LN2_LO) are programmed by exp_init<false, scale, clamp, true>; the polynomial
// coefficients are reloaded into LREG6/7 for each pair of rows, r0 as an fp16 immediate.
constexpr float EXP_FP32_NEG_LN2_LO = -1.42860677e-6f;  // LREG14, 0xB5BFBE8E
constexpr float EXP_FP32_C2 = 4.16695364e-2f;           // 0x3D2AADAD
constexpr float EXP_FP32_C3 = 1.66664720e-1f;           // 0x3E2AAA28
constexpr float EXP_FP32_C4 = 4.99999851e-1f;           // 0x3EFFFFFB
constexpr std::uint16_t EXP_FP32_R0_FP16A = 0x15A5;     // EXP_FP32_P0 = 1.37805939e-3f, exact in fp16

// The same polynomial with one-instruction coefficients, for kernels without a free LREG to hold the fp32 ones. P0, P1
// and C2 are fp16 and C4 is 0.5; C3 stays fp32 and is refitted to absorb their rounding. Over |f| <= ln2/2 the
// relative error in fp32 arithmetic is 7.8e-8, against 6.4e-8 for the coefficients above. They only work as a set.
constexpr std::uint16_t EXP_FP32_SHORT_P0_FP16A = 0x1612;  // 1.48201e-3
constexpr std::uint16_t EXP_FP32_SHORT_P1_FP16A = 0x204A;  // 8.37708e-3
constexpr std::uint16_t EXP_FP32_SHORT_C2_FP16A = 0x2955;  // 4.16565e-2
constexpr float EXP_FP32_SHORT_C3 = 1.66664196e-1f;
constexpr std::uint16_t EXP_FP32_SHORT_C4_FP16B = 0x3F00;  // 0.5

constexpr std::uint16_t EXP_FP32_INF_FP16B = 0x7F80;  // +inf as an fp16b SFPMULI immediate

// LREG = BITS as two SFPLOADI immediates, lower half first as the sfpi form loads them; BITS is a template argument
// so both words stay compile-time TTI_ encodings.
template <std::uint32_t LREG, std::uint32_t BITS>
inline void _sfpu_exp_fp32_load_imm32_() {
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFFu);
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
}

// DST = SRC * 2^INT with the overflow and underflow lanes of _sfpu_exp_fp32_accurate_<false>. SRC is the polynomial in
// about [0.7, 1.42], INT a two's complement integer. On entry DST holds the overflow result, which lanes with a biased
// exponent >= 255 keep; lanes with one <= 0 get 0. Clobbers EXP and SCRATCH; SCRATCH may be INT.
template <std::uint32_t SRC, std::uint32_t INT, std::uint32_t DST, std::uint32_t EXP, std::uint32_t SCRATCH>
sfpi_inline void _sfpu_exp_fp32_assemble_() {
    TTI_SFPEXEXP(0, SRC, EXP, sfpi::SFPEXEXP_MOD1_NODEBIAS);
    TTI_SFPIADD(0, INT, EXP, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(0xF01 /* -255 */, EXP, SCRATCH, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, EXP, DST, 0);
    TTI_SFPSETEXP(0, SRC, DST, 0);
    TTI_SFPIADD(0xFFF /* -1 */, EXP, EXP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, DST, 0);
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
}

/**
 * @brief _sfpu_exp_fp32_accurate_<false> over ITERATIONS vectors, two rows at a time.
 *
 * Same algorithm and constants as the sfpi form. Rows d and d + 1 run in lockstep: row d uses LREG0..2, row d + 1 uses
 * LREG3..5, and each multiply-add of one row fills the latency slot of the other's. That leaves LREG6/7 for the
 * polynomial coefficients, which are reloaded for each pair. An odd last vector runs alone.
 *
 * Nothing is recorded, so the replay buffer is left as it was. Row d + 1 is loaded from offset 2, so the ADDR_MOD_6 of
 * the stores must advance DEST by 2. The overload below takes any step; SCALE_FP32 has no default so that a call
 * without it selects that overload.
 *
 * A bf16 scale (SCALE_FP32 false) is an SFPMULI immediate. An fp32 scale does not fit one, so it is reloaded into
 * LREG6 (LREG2 for an odd last vector) before the multiply.
 *
 * @tparam SCALE_EN: Multiply the input by exp_base_scale_factor first
 * @tparam ITERATIONS: Vectors per call
 * @tparam SCALE_FP32: exp_base_scale_factor is float32 bits; otherwise bfloat16 bits in the low 16 bits
 * @param exp_base_scale_factor: the scale, read when SCALE_EN.
 * @note Requires exp_init<false, scale, clamp, true> (LREG12..14). Writes LREG0..7.
 * @note LREG12..14 are the SFPU's shared programmable constants (sfpi::vConstFloatPrgm0..2). Other SFPU ops'
 * inits (reciprocal, tanh, sqrt, typecast, reduce, ...) reprogram them, so any such init between exp_init and
 * this call makes the body read their values as 1/ln2 and -ln2: re-run exp_init after it. This is the same
 * contract as the bf16 body (_sfpu_exp_21f_bf16_tti_), which takes LREG12..13 from exp_init the same way, and
 * new to the fp32 DEST path: the sfpi form this replaces (still the Wormhole fp32 path) loads every constant
 * as an immediate, so an exp_init, other init, exp sequence that was correct with it is not correct here.
 */
template <bool SCALE_EN, int ITERATIONS, bool SCALE_FP32>
inline void _sfpu_exp_fp32_accurate_tti_(const std::uint32_t exp_base_scale_factor) {
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        // Loads: row 0 from offset 0, row 1 from offset 2
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);

        if constexpr (SCALE_EN) {
            if constexpr (SCALE_FP32) {
                _sfpu_load_imm32_(p_sfpu::LREG6, exp_base_scale_factor);
                TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
                TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            } else {
                TT_SFPMULI(static_cast<std::uint16_t>(exp_base_scale_factor), p_sfpu::LREG1, 0);
                TT_SFPMULI(static_cast<std::uint16_t>(exp_base_scale_factor), p_sfpu::LREG4, 0);
            }
        }

        // LREG2 = j0 = a0 / ln2; LREG5 = j1 = a1 / ln2 (LREG12 = LOG2E)
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);

        // LREG2 = sm0 = round(j0) as sign-magnitude int16; LREG5 = sm1 = round(j1)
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

        // LREG0 = float(sm0); LREG3 = float(sm1)
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(p_sfpu::LREG5, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);

        // LREG1 = f0 = a0 - j0 * ln2 (part 1: LREG13 = NEG_LN2_HI); LREG4 = f1
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG13, p_sfpu::LREG4, p_sfpu::LREG4, 0);

        // Part 2: LREG14 = NEG_LN2_LO
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, p_sfpu::LREG4, 0);

        // LREG2 = i0 = two's complement of sm0; LREG5 = i1 = two's complement of sm1
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        TTI_SFPCAST(p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPCAST_MOD1_INT32_TO_SM32);

        // Horner polynomial: r = (((P0 * f + P1) * f + C2) * f + C3) * f + C4
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_R0_FP16A);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, Converter::as_uint(EXP_FP32_P1)>();
        TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG7, p_sfpu::LREG3, 0);

        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C2)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C3)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C4)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG3, 0);

        // y = r * f + 1
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);

        // r = y * f + 1
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG4, 0);

        // y *= inf
        TTI_SFPMULI(EXP_FP32_INF_FP16B, p_sfpu::LREG0, 0);
        TTI_SFPMULI(EXP_FP32_INF_FP16B, p_sfpu::LREG3, 0);

        // Exponent assembly, overflow/underflow, store (row 0 then row 1)
        // Row 0
        _sfpu_exp_fp32_assemble_<p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG7>();
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);

        // Row 1
        _sfpu_exp_fp32_assemble_<p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG7>();
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    }

    if constexpr (ITERATIONS % 2 != 0) {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        if constexpr (SCALE_EN) {
            if constexpr (SCALE_FP32) {
                _sfpu_load_imm32_(p_sfpu::LREG2, exp_base_scale_factor);
                TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
            } else {
                TT_SFPMULI(static_cast<std::uint16_t>(exp_base_scale_factor), p_sfpu::LREG1, 0);
            }
        }
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_R0_FP16A);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST,
            0,
            p_sfpu::LCONST_0,
            p_sfpu::LREG3,
            p_sfpu::LREG3,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_P1)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C2)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C3)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C4)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPMULI(EXP_FP32_INF_FP16B, p_sfpu::LREG0, 0);
        _sfpu_exp_fp32_assemble_<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG3>();
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    }
}

/**
 * @brief _sfpu_exp_fp32_accurate_<false> over ITERATIONS vectors, one row at a time, for any DEST step.
 *
 * For callers that set their own ADDR_MOD_6 step: tt-train's SDPA steps by 4 to visit only the even columns. Each row
 * is loaded and stored at the current DEST position, so the step is free. Bit-identical to the interleaved body above.
 *
 * The first 15 instructions (16 with SCALE_EN) are recorded into the SFPU's replay slots and replayed. The other 9 are
 * issued inline: the whole body would spill into the slots where matmul keeps its MVMUL sequence.
 *
 * @tparam SCALE_EN: Multiply the input by exp_base_scale_factor first
 * @tparam ITERATIONS: Vectors per call
 * @param exp_base_scale_factor: bfloat16 bits of the scale in the low 16 bits, read when SCALE_EN.
 * @note Requires exp_init<false, scale, clamp, true> (LREG12..14), as the interleaved body does. Writes LREG0..7 and
 * replay slots [0, 15 + SCALE_EN).
 */
template <bool SCALE_EN, int ITERATIONS>
inline void _sfpu_exp_fp32_accurate_tti_(const std::uint32_t exp_base_scale_factor) {
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, Converter::as_uint(EXP_FP32_P1)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG5, Converter::as_uint(EXP_FP32_C2)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C3)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, Converter::as_uint(EXP_FP32_C4)>();

    // Instructions the head emits; MUST match the lambda exactly (load_replay_buf does not check the count, and a
    // mismatch misaligns every replay):
    //   SFPLOAD, [SFPMULI scale], SFPMUL, SFPLOADI r0, SFP_STOCH_RND, SFPCAST,
    //   2 SFPMAD (f), 4 SFPMAD (Horner), SFPCAST, 2 SFPMAD (y, r), SFPMULI inf      = 15 + SCALE_EN
    constexpr std::uint32_t HEAD_LEN = 15 + (SCALE_EN ? 1 : 0);
    static_assert(HEAD_LEN <= ckernel::math::replay_buf_offset, "the head must stay inside the SFPU's replay slots");

    auto head = [exp_base_scale_factor] {
        // LREG1 = a (times the scale); LREG3 = j = a / ln2; LREG0 = r0
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        if constexpr (SCALE_EN) {
            TT_SFPMULI(static_cast<std::uint16_t>(exp_base_scale_factor), p_sfpu::LREG1, 0);
        }
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_R0_FP16A);
        // LREG3 = sm = round(j) as a sign-magnitude int16; LREG2 = j = float(sm)
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST,
            0,
            p_sfpu::LCONST_0,
            p_sfpu::LREG3,
            p_sfpu::LREG3,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        // LREG1 = f = a - j ln2, two parts
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        // LREG0 = r = (((r0 f + c1) f + c2) f + c3) f + c4;
        // LREG3 = i = two's complement of sm, in the chain's shadow
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
        // INT32_TO_SM32 is its own inverse on sign-magnitude values, so on sm it gives the two's complement the
        // sfpi form builds with abs and copysgn. Exact because FP32_TO_SMAG16 never produces SM -0, the one input
        // where the two would differ.
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        // LREG0 = y = r f + 1; LREG1 = r = y f + 1; y *= inf
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPMULI(EXP_FP32_INF_FP16B, p_sfpu::LREG0, 0);
    };
    auto tail = [] {
        _sfpu_exp_fp32_assemble_<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG3>();
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    };

    // The first vector records the head while executing it; load_replay_buf brackets the record with
    // disable_gathering()/enable_gathering() when ENABLE_GATHERING is defined.
    load_replay_buf<Exec>(0 /*start*/, HEAD_LEN, head);
    tail();
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, HEAD_LEN, 0, 0);
        tail();
    }
}

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_(sfpi::vFloat val);

// is_fp32_dest_acc_en == false
template <>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_<false>(sfpi::vFloat val) {
    return _sfpu_exp_21f_bf16_<false>(val);
}

// is_fp32_dest_acc_en == true
template <>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_<true>(sfpi::vFloat val) {
    return _sfpu_exp_fp32_accurate_(val);
}

sfpi_inline sfpi::vFloat _sfpu_exp_(sfpi::vFloat val) {
    // If exponent is > -1 extract it and replace with -1
    sfpi::vInt exp = exexp(val);
    v_if(exp >= 0) { val = setexp(val, 126); }
    v_endif;

    // Run series in Horner form
    sfpi::vFloat tmp = val * 0.8373f + sfpi::sFloat16b(0.863281f);
    val = val * tmp + 1.0f;

    v_if(exp >= 0) {
        val = val * val;
        for (int s_iter = 0; s_iter < 7; s_iter++) {
            exp = exp - 1;
            // Narrow predication on each loop
            v_and(exp >= 0);
            val = val * val;
        }
    }
    v_endif;

    return val;
}

// SCALE_EN multiplies the input by exp_base_scale_factor, a float32 bit pattern, before the exp.
template <bool SCALE_EN, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _ckernel_sfpu_exp_accurate_fp32_scale_(
    sfpi::vFloat val, const std::uint32_t exp_base_scale_factor) {
    if constexpr (SCALE_EN) {
        val = val * sfpi::vFloat(Converter::as_float(exp_base_scale_factor));
    }
    sfpi::vFloat result = _sfpu_exp_accurate_<is_fp32_dest_acc_en>(val);
    return result;
}

// SCALE_EN multiplies the input by exp_base_scale_factor, bfloat16 bits in the low 16 bits, before the exp; callers
// outside tt-metal pass bf16 bits here, the float32-scale form is _ckernel_sfpu_exp_accurate_fp32_scale_.
template <bool SCALE_EN, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _ckernel_sfpu_exp_accurate_(sfpi::vFloat val, const std::uint32_t exp_base_scale_factor) {
    if constexpr (SCALE_EN) {
        val = val * sfpi::sFloat16b(exp_base_scale_factor);
    }
    return _ckernel_sfpu_exp_accurate_fp32_scale_<false, is_fp32_dest_acc_en>(val, p_sfpu::kCONST_1_FP32);
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool SCALE_EN = false,
    int ITERATIONS = 8,
    bool CLAMP_NEGATIVE = true,
    bool SCALE_FP32 = false>
void calculate_exponential(
    const std::uint32_t exp_base_scale_factor = SCALE_FP32 ? p_sfpu::kCONST_1_FP32 : p_sfpu::kCONST_1_FP16B) {
    if constexpr (SCALE_EN && SCALE_FP32) {
        // The scale is float32 bits. A bfloat16 scale passed with SCALE_FP32 reads as a subnormal (zero exponent,
        // non-zero mantissa), which the SFPU flushes to zero: every output would silently be exp(0).
        LLK_ASSERT(
            (exp_base_scale_factor & 0x7F800000u) != 0 || (exp_base_scale_factor & 0x007FFFFFu) == 0,
            "exp scale is a subnormal float32: a bfloat16 scale passed as float32 bits?");
    }
    if constexpr (!APPROXIMATION_MODE) {
        if constexpr (!is_fp32_dest_acc_en) {
            // bfloat16-accurate path: hand-tuned TTI exp_21f kernel.
            // CLAMP_NEGATIVE is forwarded for API symmetry with the WH kernel,
            // but on BH the negative-input handling is applied unconditionally
            // because the SFPGT mask hides in an SFPMAD latency window and is
            // effectively free (no other instruction to interleave with SFPMAD).
            _sfpu_exp_21f_bf16_tti_<SCALE_EN, is_fp32_dest_acc_en, CLAMP_NEGATIVE, ITERATIONS, SCALE_FP32>(
                exp_base_scale_factor);
        } else {
            // The replayed form uses no SFPLOADMACRO, but DISABLE_SFPLOADMACRO (TT_METAL_DISABLE_SFPLOADMACRO, the
            // simulator build) selects the sfpi form here too, so that switch gives the plain reference stream.
            // TensixSfpuExpFp32ReplayBitExact builds both forms through it and skips when the variable is set.
#ifdef DISABLE_SFPLOADMACRO
            for (int d = 0; d < ITERATIONS; d++) {
                sfpi::vFloat val = sfpi::dst_reg[0];
                if constexpr (SCALE_FP32) {
                    sfpi::dst_reg[0] = _ckernel_sfpu_exp_accurate_fp32_scale_<SCALE_EN, is_fp32_dest_acc_en>(
                        val, exp_base_scale_factor);
                } else {
                    sfpi::dst_reg[0] =
                        _ckernel_sfpu_exp_accurate_<SCALE_EN, is_fp32_dest_acc_en>(val, exp_base_scale_factor);
                }
                sfpi::dst_reg++;
            }
#else
            _sfpu_exp_fp32_accurate_tti_<SCALE_EN, ITERATIONS, SCALE_FP32>(exp_base_scale_factor);
#endif
        }
    } else if constexpr (APPROXIMATION_MODE && CLAMP_NEGATIVE) {
#ifdef DISABLE_SFPLOADMACRO
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
            TTI_SFPSWAP(0, p_sfpu::LREG14, p_sfpu::LREG0, 9);
            TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
            TTI_SFP_STOCH_RND(
                0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
            TTI_SFPSHFT(15, p_sfpu::LREG0, p_sfpu::LREG0, 1);
            TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
            sfpi::dst_reg++;
        }
#else
        // Code below is hand-unrolled for 8 iterations
        // so it doesn't respect ITERATIONS. TODO: tt-llk#1486
        // static_assert(ITERATIONS == 8);

        // Sanitize the input values by loading from DEST, comparing against the value -88.5, and if the input value is
        // more negative than that, swap the input value with -88.5 and store back to DEST
        //  - in other words, after the sanitize step, the values in DEST will be in the range {-88.5 , +inf}

        // Macro Sequence Register 1 configured to read back in the original values from dest, sanitize them to a range
        // we can handle, and then store them back to dest
        //  LD     : bring in the original value from DEST (y)
        //  MAD    : unused
        //  ROUND  : unused
        //  SIMPLE : SWAP the larger value of y and -88.5 into the LREG
        //  STORE  : store the sanitized value back to dest
        TTI_SFPLOADMACRO(
            4,
            0,
            ADDR_MOD_7,
            0);      // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[0] for loaded value - Dest offset  0 is
                     // targeting the even columns for rows   3: 0
        TTI_SFPNOP;  // NOP is necessary because the SWAP operation takes 2 cycles and unfortunately is not pipelined
        TTI_SFPLOADMACRO(
            5,
            0,
            ADDR_MOD_7,
            2);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[1] for loaded value - Dest offset  2 is
                 // targeting the odd  columns for rows   3: 0
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            6,
            0,
            ADDR_MOD_7,
            4);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[2] for loaded value - Dest offset  4 is
                 // targeting the even columns for rows   7: 4
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            7,
            0,
            ADDR_MOD_7,
            6);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[3] for loaded value - Dest offset  6 is
                 // targeting the odd  columns for rows   7: 4
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            4,
            0,
            ADDR_MOD_7,
            8);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[0] for loaded value - Dest offset  8 is
                 // targeting the even columns for rows  11: 8
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            5,
            0,
            ADDR_MOD_7,
            10);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[1] for loaded value - Dest offset 10 is
                  // targeting the even columns for rows  11: 8
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            6,
            0,
            ADDR_MOD_7,
            12);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[2] for loaded value - Dest offset 12 is
                  // targeting the odd  columns for rows  15:12
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(
            7,
            0,
            ADDR_MOD_7,
            14);  // MACRO Sequence Register 1: LD, SWAP, STORE - uses LREG[3] for loaded value - Dest offset 14 is
                  // targeting the even columns for rows  15:12
        // NOP not needed in this spot because the next LoadMacro is a computational macro which doesn't immediately use
        // the SIMPLE unit

        // Macro Sequence Register 0 configured to read back in the sanitized values and calculate the approximate
        // exponential value
        //  LD     : the sanitized value from DEST (y)
        //  MAD    : compute (A * y) + (B-C)  , where A = (2^8)/ln(2) , B = 127 * (2^8) , C = Adjustment parameter of
        //  roughly 11.2 to minimize error ROUND  : convert the MAD result from FP32 to a 16-bit unsigned integer using
        //  stochastic rounding SIMPLE : shift the 16-bit integer to the left by 15 bits to place the MSB of the
        //  computed value into the MSB of the exponent bits of the fp32 format STORE  : store the shifted value back to
        //  dest
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses
                                                // LREG[0] for loading and intermediate results
                                                // - Dest offset  0 is targeting the even columns for rows   3: 0
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 2);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses
                                                // LREG[1] for loading and intermediate results
                                                // - Dest offset  2 is targeting the odd  columns for rows   3: 0
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_7, 4);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses
                                                // LREG[2] for loading and intermediate results
                                                // - Dest offset  4 is targeting the even columns for rows   7: 4
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_7, 6);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses
                                                // LREG[3] for loading and intermediate results
                                                // - Dest offset  6 is targeting the odd  columns for rows   7: 4
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 8);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses
                                                // LREG[0] for loading and intermediate results
                                                // - Dest offset  8 is targeting the even columns for rows  11: 8
        TTI_SFPLOADMACRO(
            1,
            0,
            ADDR_MOD_7,
            10);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses LREG[1] for loading and
                  // intermediate results - Dest offset 10 is targeting the even columns for rows  11: 8
        TTI_SFPLOADMACRO(
            2,
            0,
            ADDR_MOD_7,
            12);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses LREG[2] for loading and
                  // intermediate results - Dest offset 12 is targeting the odd  columns for rows  15:12
        TTI_SFPLOADMACRO(
            3,
            0,
            ADDR_MOD_7,
            14);  // MACRO Sequence Register 0: LD, MAD, ROUND, SHIFT and STORE - uses LREG[3] for loading and
                  // intermediate results - Dest offset 14 is targeting the even columns for rows  15:12
        // NOP needed to allow time for the final Computation Loadmacro to complete before returning to the Sanitation
        // Loadmacro at the top for the next iteration
        //  - to be completely safe, use 3 NOP; in practice 1 seems to be enough, probably because the overhead of the
        //  DEST INCRW stuff introduces 2 cycles of delay
        TTI_SFPNOP;
        // TTI_SFPNOP;
        // TTI_SFPNOP;
#endif
    }
#ifdef DISABLE_SFPLOADMACRO
    else if constexpr (APPROXIMATION_MODE) {
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
            TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
            TTI_SFP_STOCH_RND(
                0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_INT16);
            TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG1, 5);  // lreg[1] = lreg[0] << 15
            TTI_SFPSETSGN(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);  // lreg[0] preserves sign, copies e/m from lreg[1]
            TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
            sfpi::dst_reg++;
        }
    }
#else
    else if constexpr (APPROXIMATION_MODE && ITERATIONS == 8) {
        // =======================================================================
        // 8-element version using replay buffer.
        // Total: ~20 cycles for 8 elements = 2.5 cycles/element
        //
        // Uses 1 replay of the 16-instruction pattern.
        // First 2 SHFT2s are dummy (timing placeholders), then 6 real SHFT2s.
        // Drain phase handles final 2 SHFT2s.
        // =======================================================================

        // Single replay of 16 instructions = 8 LM + 8 SHFT2 (2 dummy + 6 real).
        TTI_REPLAY(0, 16, 0, 0);

        // Drain: SHFT2[6-7].
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);  // SHFT2[6]
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);  // SHFT2[7]
        TTI_SFPNOP;
        TTI_SFPNOP;
    } else if constexpr (APPROXIMATION_MODE && ITERATIONS == 32) {
        // =======================================================================
        // 32-element version using replay buffer.
        // Total: ~68 cycles for 32 elements = 2.125 cycles/element
        //
        // Uses 2 replays of the 32-instruction pattern.
        // First 2 SHFT2s are dummy (timing placeholders), then 30 real SHFT2s.
        // Drain phase handles final 2 SHFT2s.
        // =======================================================================

        // 2 replays of 32 instructions = 32 LM + 32 SHFT2 (2 dummy + 30 real).
        TTI_REPLAY(0, 32, 0, 0);
        TTI_REPLAY(0, 32, 0, 0);

        // Drain: SHFT2[30-31].
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);  // SHFT2[30]
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);  // SHFT2[31]
        TTI_SFPNOP;
        TTI_SFPNOP;
    } else if constexpr (APPROXIMATION_MODE) {
        static_assert(
            ITERATIONS == 8 || ITERATIONS == 32, "This version of exponential only supports 8 or 32 iterations.");
    }
#endif
}

template <bool APPROXIMATION_MODE, std::uint32_t scale, bool CLAMP_NEGATIVE, bool is_fp32_dest_acc_en>
void exp_init() {
    // Common SFPU init (SFPU config register + counter reset), then the op-specific
    // exp setup below -- one self-contained init, no separate shared-common-init call. Same functionality as
    // _llk_math_eltwise_unary_sfpu_init_<exponential>() (exp uses ADDR_MOD_6 and ADDR_MOD_7 at their invariants).
    sfpu::_init_sfpu_config_reg();
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (APPROXIMATION_MODE && CLAMP_NEGATIVE) {
        // Algorithm is adapted from:
        //      A Fast, Compact Approximation of the Exponential Function
        //      Nicol N. Schraudolph
        //      IDSIA, Lugano, Switzerland

        // First, set up constant values which are needed for the computation
        //      We will first sanitize the input values (y) to be in the range that won't cause underflow, which for our
        //      hardware means we need to limit negative values to be greater than or equal to -88.5 The computation
        //      that is needed is (A * y) + (B - C) , where A = (2^8)/ln(2) , B = 127 * (2^8) , C = Adjustment parameter
        //      of roughly 11.2 to minimize error
        //          - NOTE: we would like to be able to use 2^23 instead of 2^8 and compute a 32-bit quantity, but our
        //          hardware only supports rounding FP32 into a 16-bit integer, so we use 2^8 and then shift left by 15
        //          bits after rounding
        //      So we will set up the following constants:
        //          LREG[14] =       =    -88.5               = 0xc2b10000
        //          LREG[12] = A     =    369.329925537109375 = 0x43b8aa3b
        //          LREG[13] = (B-C) =  32500.818359375       = 0x46fde9a3

        constexpr float LN2_RECIP = 1.4426950408889634f;
        constexpr float A = 256.0f * LN2_RECIP;
        constexpr float B_minus_C = 32500.818359375f;
        constexpr float THRESHOLD = -88.5f;

        constexpr float scale_fp32 = __builtin_bit_cast(float, scale);

        constexpr float A_scaled = A * scale_fp32;
        constexpr float THRESHOLD_scaled = THRESHOLD / scale_fp32;

        TTI_SFPLOADI(0, 0xA, Converter::lo16(THRESHOLD_scaled));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(THRESHOLD_scaled));
        TTI_SFPCONFIG(0, 14, 0);  // SFPCONFIG Dest 14 = LREG[14] =            -88.5               = 0xc2b10000

        TTI_SFPLOADI(0, 0xA, Converter::lo16(A_scaled));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(A_scaled));
        TTI_SFPCONFIG(0, 12, 0);  // SFPCONFIG Dest 12 = LREG[12] = A     =    369.329925537109375 = 0x43b8aa3b

        TTI_SFPLOADI(0, 0xA, Converter::lo16(B_minus_C));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(B_minus_C));
        TTI_SFPCONFIG(0, 13, 0);  // SFPCONFIG Dest 13 = LREG[13] = (B-C) =  32500.818359375       = 0x46fde9a3

#ifndef DISABLE_SFPLOADMACRO
        // Next, set up the macro instructions which will be necessary
        //  - for the sanitize function: we will need a SWAP instruction
        //  - for the main computation function: we will need MAD, ROUND, and SHIFT instructions

        // There are two ways to program the macro instruction registers, and this setup leverages both ways
        //  - we can either use the SFPCONFIG flow, by setting up the bits of the instruction into LREG[0] and then
        //  targeting the Macro instruction register
        //  - or we can use the shortcut / backdoor load method which relies on having some illegal destination register
        //  values as part of the instruction

        // Use SFPCONFIG method for the SWAP instruction, since we want the SWAP itself to use a destination register
        // which is not normally a legal value
        //      (we are cheating a bit here, since we only care about one half of the swap and we want to use a constant
        //      for the other half)
        //
        //              imm12 = 0,       lreg_src_c = 0 (will be fed by value loaded from Dest into Loadmacro
        //              lreg_dest),  lreg_dest = LREG[14] = - 88.5, instr_mod1 = 1 swap the values with the larger of
        //              the two ending up in lreg_dest -> but we will use the Loadmacro lreg_dest register as output
        // TTI_SFP_SWAP(0,               0, 14,                            1);
        TTI_SFPLOADI(0, 0xA, 0x00E1);
        TTI_SFPLOADI(0, 0x8, 0x9200);
        TTI_SFPCONFIG(
            0, 0, 0);  // SFPCONFIG Dest 0 = Programmable Macro instruction 0: TTI_SFPSWAP(0, 0, 14, 1); // compare
                       // against LREG[14] (-88.5), and put the larger value into LREG[loadmacro_lreg_dest]
        TTI_SFPNOP;

        // Backdoor load of Macro Instruction 1
        // Dummy version of MAD instruction with lreg_dest = 4'b11_01 = 13 to install into Programmable Macro
        // instruction register 1, which is Macro Instruction Register 5
        TTI_SFPMAD(12, 0, 13, 13, 0);  // MACRO Instruction 1 <--- lreg X = lreg[12] (A) * lreg[0] (y) + lreg[13] (B-C)

        // Backdoor load of Macro Instruction 2
        // ROUND instruction to convert FP32 result into an integer value (int16)
        //                Stochastic = 0,  Imm(Descale),  SrcB(unused),   SrcC(input value),  Lreg_dest = 14 to install
        //                in Programmable Macro Instruction reg 2'b10,  instr_mod1 = 14 to treat input as fp32, output
        //                as unsigned int16, use imm as descale
        TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, 14);  // Round to unsigned Int16

        // Backdoor load of Macro Instruction 3
        // If using the unsigned int rounding mode, then shift by 15; SHL to move integer bits to exponent;
        TTI_SFPSHFT(
            15,
            0,
            15,
            1);  // imm = 15 to shift left by 15 bits; lreg_c = 0 (will use macro reg); lreg_dest = 15 to install in
                 // Programmable Macro Instruction reg 2'b11, which is Macro Instruction Register 7

        // So at this point, we have the following instructions loaded into our macro registers:
        //
        // 00: (no macro instruction, just execute whatever is issued from Tensix) <-- these are fixed / not
        // programmable 01: ( Rsvd                                                            ) <-- these are fixed /
        // not programmable 02: ( NOP                                                             ) <-- these are fixed
        // / not programmable 03: ( SFPSTORE                                                        ) <-- these are
        // fixed / not programmable 04: TTI_SFPSWAP       (0, 0, 11, 1) 05: TTI_SFPMAD        (12, 0, 13, 13, 0) 06:
        // TTI_SFP_STOCH_RND (1, 0, 0, 0, 14, 14) 07: TTI_SFPSHFT       (15,0,15,1)

        // Now we want to set up our two sequences

        // Sequence 1 setup: we want to Load, SWAP, <delay>, Store
        //       Delay slot:                  0     1        2
        //                                                                                                                                                                                                 Use
        //                                                                                                                                                                                                 Loaded  Result          Macro
        //                                                                                                                                                                                                 Value   Value   Delay   Instruction
        //                                                                                                                                                                                                 SRCB    Stage   Slot    Select
        TTI_SFPLOADI(
            0,
            0xA,
            0x0004);  // slot1 : SIMPLE UNIT, want SWAP  instruction which is in macro instruction mux[4], delayed by 0
                      // ; not using staging flop as dest; not using load reg as srcb : 8'b0_______0_______000_____100
                      // = 0x04 slot2 : MAD    UNIT, unused : 8'b0_______0_______000_____000          = 0x00
        TTI_SFPLOADI(
            0, 0x8, 0x1300);  // slot3 : ROUND  UNIT, unused : 8'b0_______0_______000_____000          = 0x00 slot4 :
                              // STORE  UNIT, want STORE instruction which is in macro instruction mux[3], delayed by 2
                              // ; not using staging flop as src ; : 8'b0_______0_______010_____011          = 0x13
        TTI_SFPCONFIG(0, 5, 0);  // SFPCONFIG Dest 5 = Macro Sequence Register 1

        // Sequence 0 setup: we want to Load, MAD, <delay>, ROUND, SHIFT, Store
        //       Delay slot:                  0    1        2      3      4
        //                                                                                                                                                                                                 Use
        //                                                                                                                                                                                                 Loaded  Result          Macro
        //                                                                                                                                                                                                 Value   Value   Delay   Instruction
        //                                                                                                                                                                                                 SRCB    Stage   Slot    Select
        TTI_SFPLOADI(
            0,
            0xA,
            0x85DF);  // slot1 : SIMPLE UNIT, want SHIFT instruction which is in macro instruction mux[7], delayed by 3
                      // ;     using staging flop as dest; using load reg as srcb : 8'b1_______1_______011_____111 =
                      // 0xDF slot2 : MAD    UNIT, want MAD   instruction which is in macro instruction mux[5], delayed
                      // by 0 ; not using staging flop as dest;     using load reg as srcb :
                      // 8'b1_______0_______000_____101 = 0x85
        TTI_SFPLOADI(
            0,
            0x8,
            0x6316);  // slot3 : ROUND  UNIT, want ROUND instruction which is in macro instruction mux[6], delayed by 2
                      // ; not using staging flop as dest; using : 8'b0_______0_______010_____110          = 0x16 slot4
                      // : STORE  UNIT, want STORE instruction which is in macro instruction mux[3], delayed by 4 ;
                      // using staging flop as src ;     using                  : 8'b0_______1_______100_____011 = 0x63
        TTI_SFPCONFIG(0, 4, 0);  // Load it into macro sequence register 0 (destination = 4)

        // Reset LoadMacroConfig[Lane].Misc for all lanes, in case it has been previously set by another use of macros.
        TTI_SFPCONFIG(0, 8, 1);
#endif
    } else if constexpr (APPROXIMATION_MODE) {
        // ===================================================================
        // Based on "A Fast, Compact Approximation of the Exponential Function" by Schraudolph.
        //
        // The Schraudolph algorithm computes exp(x) by exploiting the fact that IEEE 754 floats
        // encode values as 2^(exponent) * (1 + mantissa), where the bit-pattern read as an integer
        // is linear in log2(value). This allows exp(x) to be computed as i = A*x + (B-C)
        // when reinterpreted as float.
        // This implementation adds an explicit sign-setting step (SETSGN) to ensure outputs are
        // negative for inputs below ~-88, where the algorithm would otherwise produce incorrect values.
        // To get a correct result for inputs below ~-88 the output of this function must be ReLU'd.
        // In this implementation, for inputs above 0.72 the output saturates to exp(0.72).
        // Valid input range: [-88, 0.72] with no following ReLU, [-inf, 0.72] with ReLU.
        //
        // Constants:
        //   LREG[12] = A = 256.0 * (1/ln2) = 369.329925537109375
        //   LREG[13] = B - C = 32500.818359375
        //   LREG[14] = 15 (shift amount for SFPSHFT2)
        //
        // Macro Instructions (backdoor loaded):
        //   Macro 5: MAD        - compute i = A * x + (B-C)
        //   Macro 6: STOCHRND   - convert to INT16 (sign-magnitude format)
        //   Macro 7: SETSGN     - restore sign from STOCHRND result to shifted value
        //
        // Macro Sequence Register 0
        //   Slot 1 (Simple): SETSGN @ delay 5, writes to LREG[16] (staging)
        //     - Bit 7 = 1: VB = loadmacro's VD (sign source from STOCHRND result)
        //     - Bit 6 = 1: VD = 16 (staging register, avoids write port conflict)
        //     - Bits 5:3 = 101: delay 5
        //     - Bits 2:0 = 111: macro 7 (SETSGN)
        //     - Encoding: 0b1_1_101_111 = 0xEF
        //
        //   Slot 2 (MAD): MAD @ delay 0
        //     - Bit 7 = 1: use loaded value as VB
        //     - Bit 6 = 0: write to LREG[lreg_dest]
        //     - Bits 5:3 = 000: delay 0
        //     - Bits 2:0 = 101: macro 5 (MAD)
        //     - Encoding: 0b1_0_000_101 = 0x85
        //
        //   Slot 3 (Round): STOCHRND @ delay 3
        //     - Bits 5:3 = 011: delay 3
        //     - Bits 2:0 = 110: macro 6 (STOCHRND)
        //     - Encoding: 0b0_0_011_110 = 0x1E
        //
        //   Slot 4 (Store): STORE @ delay 6, reads from LREG[16]
        //     - Bit 7 = 0: don't preserve VD from instruction
        //     - Bit 6 = 1: read from LREG[16] (staging register)
        //     - Bits 5:3 = 110: delay 6
        //     - Bits 2:0 = 011: macro 3 (STORE)
        //     - Encoding: 0b0_1_110_011 = 0x73
        //
        // =======================================================================

        constexpr float LN2_RECIP = 1.4426950408889634f;
        constexpr float A = 256.0f * LN2_RECIP;
        constexpr float B_minus_C = 32500.818359375f;

        constexpr float scale_fp32 = __builtin_bit_cast(float, scale);
        constexpr float A_scaled = A * scale_fp32;

        // Load constant A into LREG[12]
        TTI_SFPLOADI(0, 0xA, Converter::lo16(A_scaled));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(A_scaled));
        TTI_SFPCONFIG(0, 12, 0);

        // Load constant (B-C) into LREG[13]
        TTI_SFPLOADI(0, 0xA, Converter::lo16(B_minus_C));
        TTI_SFPLOADI(0, 0x8, Converter::hi16(B_minus_C));
        TTI_SFPCONFIG(0, 13, 0);

        // Load shift amount (15) into LREG[14] for SFPSHFT2
        // SFPSHFT2 mode 5 reads shift amount from VC register
        TTI_SFPLOADI(0, 0xA, 15);  // Lower 16 bits = 15
        TTI_SFPLOADI(0, 0x8, 0);   // Upper 16 bits = 0
        TTI_SFPCONFIG(0, 14, 0);   // Store in LREG[14]

#ifndef DISABLE_SFPLOADMACRO
        // ===================================================================
        // Program Macro Instructions via Backdoor Load
        // ===================================================================

        // Macro Instruction 1 (slot 5): MAD
        // Computes: LREG[dest] = LREG[12] * LREG[dest] + LREG[13]
        // dest=13 triggers backdoor load to Macro Instruction Register 5
        TTI_SFPMAD(12, 0, 13, 13, 0);

        // Macro Instruction 2 (slot 6): STOCHRND with INT16 mode
        // Converts FP32 to sign-magnitude integer with max magnitude 32767
        // dest=14 triggers backdoor load to Macro Instruction Register 6
        // Mode 7 = FP32_TO_INT16 (keeps sign in bit 31, clamps magnitude to 32767)
        TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, 7);

        // Macro Instruction 3 (slot 7): SETSGN
        // VC=4: reads exp/mantissa from LREG[4] (where discrete SHFT2 writes)
        // VD=15: triggers backdoor load to Macro Instruction Register 7
        // Mod1=0: sign comes from VB (which equals loadmacro's VD after override)
        //
        // When executed via LOADMACRO with sequence bits:
        //   - Bit 7=1: VB = loadmacro's VD (0-3, sign source from STOCHRND)
        //   - Bit 6=1: VD = 16 (staging register for output)
        //   - VC is preserved as 4 (exp/man source from SHFT2 result)
        TTI_SFPSETSGN(0, 4, 15, 0);

        //   Low 16 bits:  Slot2(MAD)=0x85, Slot1(Simple)=0xEF -> 0x85EF
        //   High 16 bits: Slot4(Store)=0x73, Slot3(Round)=0x1E -> 0x731E
        //   - STOCHRND delay 3: 0x1E
        //   - SETSGN delay 5: 0xEF
        //   - STORE delay 6: 0x73
        TTI_SFPLOADI(0, 0xA, 0x85EF);  // Slots 1-2: Simple=0xEF (delay 5), MAD=0x85
        TTI_SFPLOADI(0, 0x8, 0x731E);  // Slots 3-4: Round=0x1E (delay 3), Store=0x73 (delay 6)
        TTI_SFPCONFIG(0, 4, 0);        // Load into Macro Sequence Register 0 (dest=4)

        // Reset LoadMacroConfig[Lane].Misc for all lanes
        // Sets StoreMod0=0 (SRCB), UsesLoadMod0ForStore=0, UnitDelayKind=0xF
        // UnitDelayKind prevents pipeline advancement when not seeing new instructions,
        // avoiding race conditions from dest bank conflicts or other pipeline hiccups.
        TTI_SFPCONFIG(0xF00, 0x8, 0x1);

        // ===================================================================
        // Program Replay Buffer
        // ===================================================================
        // Record 32 instructions (16 LM+SHFT2 pairs) into replay buffer.
        // ADDR_MOD_6 (its dest += 2 invariant) advances DEST once per LOADMACRO.
        //
        // Pattern starts with LM(LREG0) so all LOADMACROs can be replayed.
        // The first two SHFT2s are "dummy" (operate on not-yet-loaded LREGs)
        // but provide correct pipeline timing for subsequent real SHFT2s.
        //
        // LREG pattern cycles every 4 elements:
        //   LM uses:    LREG0, LREG1, LREG2, LREG3, LREG0, ...
        //   SHFT2 uses: LREG2, LREG3, LREG0, LREG1, LREG2, ...
        // ===================================================================

        load_replay_buf(0, 32, [] {
            // 16 pairs of LM + SHFT2 (LREG pattern repeats every 4 pairs)
            // Pairs 0-1: dummy SHFT2s, Pairs 2-15: real SHFT2s for elements 0-13
            TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
            TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
            TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        });
        TTI_SFPNOP;
#endif
    } else {
        if constexpr (!is_fp32_dest_acc_en) {
            // _calculate_exponential_tti_bf16_() path:
            // LREG12 = 1/ln2
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x3fb8);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xaa3b);
            TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);

            _sfpu_load_config32_(p_sfpu::LREG13, Converter::hi16(EXP_21F_C2_FRAC), Converter::lo16(EXP_21F_C2_FRAC));
        } else {
#ifdef DISABLE_SFPLOADMACRO
            // fp32 scalar path (_sfpu_exp_fp32_accurate_) — uses the scalar
            // reciprocal LLK for negative inputs, so its constants must be
            // primed here.
            sfpu_reciprocal_init<false>();
#else
            // _sfpu_exp_fp32_accurate_tti_: DEST advances by 2 on its store (the ADDR_MOD_6
            // invariant hw_configure establishes); LREG12..14 hold 1/ln2 and -ln2 in two parts.
            _sfpu_load_config32_(p_sfpu::LREG12, Converter::hi16(EXP_FP32_LOG2E), Converter::lo16(EXP_FP32_LOG2E));
            _sfpu_load_config32_(
                p_sfpu::LREG13, Converter::hi16(EXP_FP32_NEG_LN2_HI), Converter::lo16(EXP_FP32_NEG_LN2_HI));
            _sfpu_load_config32_(
                p_sfpu::LREG14, Converter::hi16(EXP_FP32_NEG_LN2_LO), Converter::lo16(EXP_FP32_NEG_LN2_LO));
#endif
        }
    }
}

/*
 * exp(x) * 2^-SCALE_EXP to 0.9 float32 ULP, with no guards: x must lie in [0, (128 + SCALE_EXP) * ln2).
 * The power-of-two scale changes no rounding and lets a caller go past exp's own overflow at 88.72.
 * Same scheme as _sfpu_exp_fp32_accurate_; j >= 0 needs no sign handling, and ln2_hi = 355/512 is
 * fp16-exact, so j * ln2_hi is exact.
 */
template <int SCALE_EXP = 0>
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_nonneg_unsafe_(const sfpi::vFloat x) {
    const sfpi::vFloat jx = x * 1.442695f;
    const sfpi::vFloat neg_ln2_hi = -0.693359375f;
    const sfpi::vSMag16 j = sfpi::convert<sfpi::vSMag16>(jx, sfpi::RoundMode::Nearest);
    const sfpi::vFloat jf = sfpi::convert<sfpi::vFloat>(j, sfpi::RoundMode::Nearest);
    sfpi::vFloat f = jf * neg_ln2_hi + x;
    f = jf * 2.1219444e-04f + f;  // -j*ln2_lo, ln2_lo = ln2 - ln2_hi
    sfpi::vFloat r = PolynomialEvaluator::eval(
        f, 4.9999994e-01f, 1.6666515e-01f, 4.1668385e-02f, 0.00836944580078125f, 1.3818741e-03f);
    r = r * f + 1.0f;
    r = r * f + 1.0f;
    sfpi::vInt exp_r = sfpi::exexp(r, sfpi::ExponentMode::Biased);
    if constexpr (SCALE_EXP != 0) {
        exp_r = exp_r - SCALE_EXP;
    }
    return sfpi::setexp(r, exp_r + sfpi::as<sfpi::vInt>(j));
}

}  // namespace sfpu
}  // namespace ckernel
