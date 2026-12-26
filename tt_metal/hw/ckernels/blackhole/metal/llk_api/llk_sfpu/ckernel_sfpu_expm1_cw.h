// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// ======================================================================
// Shared helper: exp(x) - 1 via Cody-Waite range reduction + factored
// expm1 polynomial. Used by ELU, CELU and SELU.
//
// Algorithm: x = k*ln(2) + r, |r| <= ln(2)/2
//   expm1(r) = r * h(r), h(r) = minimax polynomial on [-ln2/2, ln2/2]
//   exp(x)-1 = (2^k - 1) + 2^k * expm1(r)
//
// BF16 h degree 4: max abs error = 1.60e-7 (Sollya remez)
// FP32 h degree 5: max abs error = 8.67e-9 (Sollya remez)
// ======================================================================

constexpr float CW_INV_LN2 = 1.4426950408889634f;
constexpr float CW_NEG_LN2_HI = -0.6931152343750000f;
constexpr float CW_NEG_LN2_LO = -3.19461832987e-05f;

// The two highest-order Horner coefficients of h(r), exported so a row-loop caller can hold them in LRegs
// (see the hoisted-constant overload below). Which polynomial they belong to follows the build, as the
// evaluation itself does.
#ifdef INP_FLOAT32
constexpr float CW_EXPM1_H_TOP1 = 8.3691505715e-03f;
constexpr float CW_EXPM1_H_TOP0 = 1.3948583510e-03f;
#else
constexpr float CW_EXPM1_H_TOP1 = 4.1875664145e-02f;
constexpr float CW_EXPM1_H_TOP0 = 8.3751315251e-03f;
#endif

// A 32-bit literal as two separate SFPLOADI instructions. sfpi emits the same two instructions for a literal, but
// always next to each other; split, each one can sit between a multiply-add and the instruction that reads its
// result, where the reader would otherwise wait one cycle.
// BITS is a template parameter so that it is a compile-time constant: given a run-time value the builtin does not
// fail, it builds the instruction at run time. Its `insn` and `id` arguments serve that case only and are 0 here.
// Low half: LReg = {0, BITS[15:0]}, writes the whole register.
template <std::uint32_t BITS, typename V>
sfpi_inline V expm1_cw_literal_low() {
    return __builtin_rvtt_sfploadi(
        ckernel::instrn_buffer, BITS & 0xFFFFu, 0 /* insn */, 0 /* id */, sfpi::SFPLOADI_MOD0_USHORT);
}
// High half: LReg[31:16] = BITS[31:16], LReg[15:0] kept. `low` is what expm1_cw_literal_low returned for the same BITS.
template <std::uint32_t BITS, typename V>
sfpi_inline V expm1_cw_literal_high(V low) {
    return __builtin_rvtt_sfploadi_lv(
        ckernel::instrn_buffer, low.get(), BITS >> 16, 0 /* insn */, 0 /* id */, sfpi::SFPLOADI_MOD0_UPPER);
}

/**
 * @brief exp(x) - 1 for x clamped to >= -87, with its five loop-invariant fp32 constants supplied by the caller.
 *
 * Each constant may be a float (materialised by SFPLOADI where used, exactly as the literal is in
 * expm1_cw_clamped(x)) or an sfpi::vFloat / vConstFloatPrgmN the caller holds across its row loop: sfpi (as of
 * 7.93.0) never hoists a literal out of a loop by itself, so in a row loop every fp32 literal otherwise costs an
 * SFPLOADI pair per row. Identical arithmetic either way. The constants are template-typed rather than
 * sfpi::vFloat because a vFloat parameter is built before the call and stays live through the body, which
 * changes the non-hoisting callers' code.
 *
 * @tparam K: Type of inv_ln2, values = <float/sfpi::vFloat>
 * @tparam HI: Type of neg_ln2_hi, values = <float/sfpi::vFloat>
 * @tparam LO: Type of neg_ln2_lo, values = <float/sfpi::vFloat>
 * @tparam T1: Type of h_top1, values = <float/sfpi::vFloat>
 * @tparam T0: Type of h_top0, values = <float/sfpi::vFloat>
 * @param x: Input value.
 * @param inv_ln2: CW_INV_LN2.
 * @param neg_ln2_hi: CW_NEG_LN2_HI.
 * @param neg_ln2_lo: CW_NEG_LN2_LO.
 * @param h_top1: CW_EXPM1_H_TOP1.
 * @param h_top0: CW_EXPM1_H_TOP0.
 * @note Only the low side is clamped. From x ~ 88.4 (k = 128) the result is NaN or +inf, and past k = 128
 *       SFPSETEXP keeps only the low 8 bits of k + 127, so 2^k wraps and the result is a wrong finite value
 *       (-1 from x ~ 89.1). Callers must overwrite those lanes (elu/selu/celu replace every x >= 0 lane) or
 *       clamp x to at most 89 first (celu does when alpha < 0).
 */
template <typename K, typename HI, typename LO, typename T1, typename T0>
sfpi_inline sfpi::vFloat expm1_cw_clamped(
    sfpi::vFloat x, K inv_ln2, HI neg_ln2_hi, LO neg_ln2_lo, T1 h_top1, T0 h_top0) {
    // Order of the instructions. The float path (range reduction, Horner chain, reconstruction) is one chain of
    // multiply-adds in which every step reads the result of the step before, and a multiply-add result is
    // written one cycle late: an instruction that reads it directly behind waits a cycle. The instructions of
    // the 2^k path (the two halves of the bias literal, the integer subtract, SFPSETEXP, two_k - 1) depend only
    // on tmp, and a coefficient literal depends on nothing, so they are placed between the steps of the float
    // path, and the compiler keeps this order. Operations, operands and the order of the float steps are those
    // of the straightforward form:
    //   tmp = x * inv_ln2 + c231;  k_f = tmp - c231;  r = k_f * neg_ln2_hi + x;  r = r + k_f * neg_ln2_lo;
    //   h = r * PolynomialEvaluator::eval(r, 1.0f, ..., h_top1, h_top0);
    //   two_k = setexp(1.0f, as<vInt>(tmp) - kC231Bias);  return (two_k - 1.0f) + two_k * h;
    // The Wormhole copy of this helper (wormhole_b0/.../ckernel_sfpu_expm1_cw.h) keeps that straightforward form on
    // purpose: this order is tuned and measured on Blackhole only. Constants, coefficients and float steps are the
    // same in both files, so a change to the numerics has to be made in both.

    // Clamp to prevent exponent underflow (k < -127 wraps setexp)
    x = sfpi::max(x, -87.0f);

    // Cody-Waite range reduction: x = k*ln(2) + r
    const sfpi::vFloat c231 = Converter::as_float(0x4B400000U);
    sfpi::vFloat tmp = x * inv_ln2 + c231;
    // 0x4B3FFF81 = 0x4B400000 - 127: fuses k_int ISUB + bias IADD into a single ISUB
    constexpr std::uint32_t kC231Bias = 0x4B3FFF81;
    sfpi::vInt k_bits = expm1_cw_literal_low<kC231Bias, sfpi::vInt>();
    sfpi::vFloat k_f = tmp - c231;
    k_bits = expm1_cw_literal_high<kC231Bias>(k_bits);
    sfpi::vFloat r = k_f * neg_ln2_hi + x;
    k_bits = sfpi::as<sfpi::vInt>(tmp) - k_bits;
    r = r + k_f * neg_ln2_lo;

    // expm1(r) = r * h(r), Horner evaluation of h from h_top0 down. The first literal coefficient is split
    // around the first step, the others are loaded where they are used.
#ifdef INP_FLOAT32
    constexpr float h_first = 4.1666239500e-02f;
#else
    constexpr float h_first = 1.6666433215e-01f;
#endif
    constexpr std::uint32_t h_first_bits = __builtin_bit_cast(std::uint32_t, h_first);
    sfpi::vFloat h_coeff = expm1_cw_literal_low<h_first_bits, sfpi::vFloat>();
    sfpi::vFloat h = h_top1 + r * h_top0;
    h_coeff = expm1_cw_literal_high<h_first_bits>(h_coeff);
    h = h_coeff + r * h;
#ifdef INP_FLOAT32
    h = 1.6666504741e-01f + r * h;
    h = 5.0000000000e-01f + r * h;
#else
    h = 4.9999371171e-01f + r * h;
#endif
    // Reconstruct: exp(x)-1 = (2^k - 1) + 2^k * expm1(r)
    sfpi::vFloat two_k = sfpi::setexp(1.0f, k_bits);
    h = 1.0f + r * h;
    sfpi::vFloat two_k_minus_1 = two_k - 1.0f;
    h = r * h;
    return two_k_minus_1 + two_k * h;
}

sfpi_inline sfpi::vFloat expm1_cw_clamped(sfpi::vFloat x) {
    return expm1_cw_clamped(x, CW_INV_LN2, CW_NEG_LN2_HI, CW_NEG_LN2_LO, CW_EXPM1_H_TOP1, CW_EXPM1_H_TOP0);
}

/**
 * @brief Programs the three Cody-Waite constants into vConstFloatPrgm0/1/2 for expm1_cw_clamped_prgm.
 *
 * Nothing else may program Prgm0..2 between this init and expm1_cw_clamped_prgm. sfpu_reciprocal_init
 * programs Prgm0 on Blackhole and all three on Wormhole, so a reciprocal cannot run in between.
 *
 * @note Call this in the kernel's init; @ref expm1_cw_clamped_prgm reads vConstFloatPrgm0-2 on every row.
 */
inline void expm1_cw_init_prgm_consts() {
    sfpi::vConstFloatPrgm0 = CW_INV_LN2;
    sfpi::vConstFloatPrgm1 = CW_NEG_LN2_HI;
    sfpi::vConstFloatPrgm2 = CW_NEG_LN2_LO;
}

/**
 * @brief Row-loop form of expm1_cw_clamped: the Cody-Waite constants come from vConstFloatPrgm0/1/2, the two
 *        top Horner coefficients from the caller.
 *
 * h_top1 / h_top0 are an sfpi::vFloat built once before the caller's loop, or a float literal where its LRegs
 * are all spoken for (one hoisted constant too many is a compile error, "there are too few lregs to hold live values",
 * never a slowdown).
 *
 * @tparam T1: Type of h_top1, values = <float/sfpi::vFloat>
 * @tparam T0: Type of h_top0, values = <float/sfpi::vFloat>
 * @param x: Input value.
 * @param h_top1: CW_EXPM1_H_TOP1, bound by the caller outside its row loop.
 * @param h_top0: CW_EXPM1_H_TOP0, bound by the caller outside its row loop.
 * @note Call @ref expm1_cw_init_prgm_consts before this function; it reads vConstFloatPrgm0-2.
 */
template <typename T1, typename T0>
sfpi_inline sfpi::vFloat expm1_cw_clamped_prgm(sfpi::vFloat x, T1 h_top1, T0 h_top0) {
    return expm1_cw_clamped(x, sfpi::vConstFloatPrgm0, sfpi::vConstFloatPrgm1, sfpi::vConstFloatPrgm2, h_top1, h_top0);
}

}  // namespace ckernel::sfpu
