// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

/*
 * The log1p(x) code is derived from code by Norbert Juffa.
 *
 * Copyright (c) 2015-2023, Norbert Juffa
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_log.h"
#include "cmath_common.h"

namespace ckernel {
namespace sfpu {

// For inputs with u = 1 + a > 0, write u = 2^k * t with t chosen in [0.75, 1.5),
// so m = t - 1 lies in [-0.25, 0.5). Then
//   log1p(a) = log(u) = k * log(2) + log1p(m).
// This implementation carries k in exponent-bit units (k << 23), which makes the
// rescaling and final k * log(2) term cheaper on SFPU.
// Inputs with 1 + a < 0 fall through to the default NaN.
// The boundary case u == 0 (a == -1) is outside the 2^k * t derivation above;
// it still evaluates to -inf via the same bit-level reduction path.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat calculate_log1p_fp32(sfpi::vFloat a) {
    sfpi::vFloat u = a + 1.0f;
    sfpi::vFloat r = std::numeric_limits<float>::quiet_NaN();

    v_if(u >= 0.0f) {
        sfpi::vFloat three_quarters = 0.75f;
        sfpi::vInt e = sfpi::as<sfpi::vInt>(three_quarters);
        sfpi::vFloat e_float;

        // Subtracting the encoding of 0.75 and then zeroing the mantissa isolates
        // the exponent-bit offset e = k << 23 for the unique k with
        // 2^(-k) * u in [0.75, 1.5).
        e = sfpi::as<sfpi::vInt>(u) - e;
        e = sfpi::as<sfpi::vInt>(sfpi::setman(sfpi::as<sfpi::vFloat>(e), 0));

        // Reinterpreting a - e applies the same 2^(-k) scaling to a.
        // Affine correction below reconstructs
        //   m <- 2^(-k) * a + (2^(-k) - 1) = 2^(-k) * (1 + a) - 1.
        sfpi::vFloat m = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - e);
        sfpi::vFloat neg_four = -4.0f;
        // Use s' = -4 * 2^(-k) instead of 4 * 2^(-k); see -0.25 for explanation.
        sfpi::vFloat s = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(neg_four) - e);

        // Use -0.25 (instead of 0.25) so we can reuse it in the bf16 Horner step later.
        sfpi::vFloat neg_quarter = -0.25f;
        sfpi::vFloat neg1 = -1.0f;
        // t = -s' / 4 - 1 = 2^(-k) - 1
        sfpi::vFloat t = __builtin_rvtt_sfpmad(neg_quarter.get(), s.get(), neg1.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        sfpi::vMag abs_e = sfpi::abs(e);

        // Minimax approximations for log1p(m) on [-0.25, 0.5]. Both paths keep the
        // exact linear term m explicit and approximate only the nonlinear
        // correction m^2 * P(m); the fp32 path keeps more terms than the
        // bf16-rounded path. fp16 or bf16 constants are used where possible to
        // reduce instruction count.
        if constexpr (is_fp32_dest_acc_en) {
            // log1p(m) ~= m + m*m * (
            //   -0x1p-1 + m * (0x1.555572p-2 + m * (-0x1.00001ap-2 + m * (0x1.998p-3 +
            //   m * (-0x1.55p-3 + m * (0x1.274p-3 + m * (-0x1.0c4p-3 + m *
            //   (0x1.b84p-4 + m * (-0x1.92cp-5)))))))))

            m = m + t;
            r = -0x1.92cp-5f;
            r = r * m + 0x1.b84p-4f;
            r = r * m + -0x1.0c4p-3f;
            r = r * m + 0x1.274p-3f;
            r = r * m + -0x1.55p-3f;
            r = r * m + 0x1.998p-3f;
            e_float = sfpi::convert<sfpi::vFloat>(abs_e, sfpi::RoundMode::Nearest);
            r = r * m + sfpi::vConstFloatPrgm1;
            s = m * m;
            r = r * m + sfpi::vConstFloatPrgm2;
            r = r * m + -0.5f;
        } else {
            // log1p(x) = x + x*x * (-0x1.008p-1 + x * (0x1.744p-2 + x * (-0x1p-2)))

            m = m + t;
            e_float = sfpi::convert<sfpi::vFloat>(abs_e, sfpi::RoundMode::Nearest);
            r = neg_quarter * m + sfpi::vConstFloatPrgm1;
            s = m * m;
            r = r * m + sfpi::vConstFloatPrgm2;
        }
        // convert<vFloat> returns |e| as a real number in exponent-bit units;
        // restore sign and multiply by log(2) * 2^(-23) to recover k * log(2).
        e_float = sfpi::copysgn(e_float, sfpi::as<sfpi::vFloat>(e));
        r = r * s + m;
        sfpi::vFloat infinity = std::numeric_limits<float>::infinity();
        r = e_float * sfpi::vConstFloatPrgm0 + r;

        // since u>=0, safely checks for u == NaN or u == inf
        v_if(sfpi::as<sfpi::vInt>(u) >= sfpi::as<sfpi::vInt>(infinity)) { r = u; }
        v_endif;
    }
    v_endif;

    return r;
}

// SFPIADD modes of the rows below: VD = VC - VD, without and with the lane flags set where the result is >= 0.
constexpr auto LOG1P_ISUB = sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr auto LOG1P_ISUB_SET_CC_GTE0 = sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0;

// SFPCAST mode of the rows below that turns e, a two's complement integer, into a sign-magnitude integer.
// InstrModCast names this mode for the opposite direction, so it is used in reverse here. That gives the same
// bits because on Blackhole the mode is one operation for both directions (SFPCAST in tt-isa-documentation:
// d = sign | (sign ? -c : c)); the two directions differ only in how 0x80000000 is read, -2^31 as the input and
// -0 as the output. e is 0x80000000 only where 1 + x is in (-1.5, -0.75], and those lanes return NaN whatever
// e is. The sibling INT32_2S_COMP_TO_INT_SIGN_MAGN (mode 2) is not this conversion on Blackhole: the same
// document describes it as the two's complement absolute value, which drops the sign.
constexpr auto LOG1P_INT_TO_SIGN_MAGN_CAST = InstrModCast::INT_SIGN_MAGN_TO_INT32_2S_COMP;

/**
 * @brief The range reduction that log1p_fp32_row and log1p_bf16_row both start with: 10 instructions, issued first
 * in the head each of the two rows records.
 *
 * In: x in LREG0, -4.0 in LREG6, -0.25 in LREG7. Out: u = x + 1 in LREG1, the reduced argument m in LREG2 and e as
 * a sign-magnitude integer in LREG4. LREG0 still holds x; LREG3 is overwritten and holds t at the end.
 */
inline void log1p_range_reduction() {
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);  // u = x + 1
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0x3f40);                  // 0.75
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG2, LOG1P_ISUB);                         // bits(u) - bits(0.75)
    TTI_SFPSETMAN(0, p_sfpu::LREG2, p_sfpu::LREG3, 1 /*mod1*/);                       // e
    TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG3, LOG1P_ISUB);                         // s = bits(-4.0) - e
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG3, 0);  // t = -0.25 * s - 1
    TTI_SFPSETMAN(0, p_sfpu::LREG2, p_sfpu::LREG2, 1 /*mod1*/);                       // e
    // e, sign-magnitude; the mode is used in the reverse direction of its InstrModCast name
    TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG4, LOG1P_INT_TO_SIGN_MAGN_CAST);
    TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG2, LOG1P_ISUB);                      // m = bits(x) - e
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG2, 0);  // m += t
}

/**
 * @brief One fp32 row of log1p(x) in place in Dest: the instructions of calculate_log1p_fp32<true>
 * in an order that issues with no stall.
 *
 * The caller holds -4.0 in LREG6 and -0.25 in LREG7. Every multiply-add is followed by a word
 * that does not read its result; the constant loads and the exponent conversion fill those
 * places. Differences from the compiled calculate_log1p_fp32, none of which changes a result:
 *  - e is formed twice with SFPSETMAN from bits(u) - bits(0.75) where the compiled body copies
 *    it with SFPMOV, because each of the two integer subtracts overwrites its operand;
 *  - e is converted with SFPCAST to sign-magnitude and then to float, which gives the value
 *    abs / convert / copysgn give for every integer. The first SFPCAST uses its mode in the reverse
 *    direction of its InstrModCast name (see LOG1P_INT_TO_SIGN_MAGN_CAST);
 *  - the polynomial runs in every lane and only the last multiply-add and the pass-through of
 *    an infinite or NaN u are predicated, so a lane with 1 + x < 0 keeps the NaN loaded into
 *    LREG5 before the compare.
 *
 * SFPSETMAN and SFPLE have no named mode constants in the tree. Their mod1 = 1 is SFPSETMAN_MOD1_ARG_IMM
 * (the mantissa comes from the immediate) and SFPLE_MOD1_SET_CC (the compare writes the lane flags) in
 * tt-isa-documentation.
 *
 * @tparam D Row of this call, 0 .. ITERATIONS-1.
 */
template <int D>
inline void log1p_fp32_row() {
    // Instructions the recorded head issues. Must match the lambda below exactly (load_replay_buf does not check the
    // count, and a mismatch misaligns every replay): 10 in log1p_range_reduction, then 4 SFPLOADI and 2 SFPMAD.
    constexpr std::uint32_t HEAD_LEN = 16;
    static_assert(HEAD_LEN <= ckernel::math::replay_buf_offset, "the head must stay inside the SFPU's replay slots");
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * D);
    if constexpr (D == 0) {
        // The record goes through load_replay_buf, which brackets it with disable_gathering() / enable_gathering()
        // when ENABLE_GATHERING is defined and compiles to the bare record otherwise.
        load_replay_buf<Exec>(0 /*start*/, HEAD_LEN, [] {
            log1p_range_reduction();
            TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATA, 0xaa4b);               // -0x1.92cp-5
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x2ee1);               // 0x1.b84p-4
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0xb031);  // -0x1.0c4p-3
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x309d);  // 0x1.274p-3
        });
    } else {
        TTI_REPLAY(0 /*start_idx*/, HEAD_LEN, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0xb154);  // -0x1.55p-3
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x3266);  // 0x1.998p-3
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf00);  // -0.5
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG3, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);  // m * m
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG3, 0);
    TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // e as float
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x7f80);             // +inf
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG2, p_sfpu::LREG3, 0);   // r = r * (m * m) + m
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x7fc0);             // result where u < 0
    TTI_SFPLE(0, p_sfpu::LREG1, p_sfpu::LCONST_0, 1 /*mod1*/);                   // u >= 0
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LREG3, p_sfpu::LREG5, 0);  // e * Prgm0 + r
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, LOG1P_ISUB_SET_CC_GTE0);        // bits(u) >= bits(inf)
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);                              // result = u
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * D);
}

/**
 * @brief One bf16 row of log1p(x) in place in Dest: the instructions of
 * calculate_log1p_fp32<false> and the rounding to bf16, in an order that issues with no stall.
 *
 * The caller holds -4.0 in LREG6 and -0.25 in LREG7, and e is formed and converted as in
 * @ref log1p_fp32_row. Two things differ from that row. m * m is kept in LREG0; LREG5 is loaded with
 * the NaN for the lanes with 1 + x < 0 before m * m is formed. And the compare comes earlier, so
 * r * (m * m) + m, the conversion of e to float, the load of +inf, the last multiply-add and the
 * pass-through of an infinite or NaN u are all predicated. A lane with 1 + x < 0 keeps the NaN in LREG5.
 *
 * @tparam D Row of this call, 0 .. ITERATIONS-1.
 */
template <int D>
inline void log1p_bf16_row() {
    // Instructions the recorded head issues. Must match the lambda below exactly (load_replay_buf does not check the
    // count, and a mismatch misaligns every replay): 10 in log1p_range_reduction, then SFPLOADI, SFPMUL, SFPLE and
    // 3 SFPMAD.
    constexpr std::uint32_t HEAD_LEN = 16;
    static_assert(HEAD_LEN <= ckernel::math::replay_buf_offset, "the head must stay inside the SFPU's replay slots");
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * D);
    if constexpr (D == 0) {
        // The record goes through load_replay_buf; see log1p_fp32_row.
        load_replay_buf<Exec>(0 /*start*/, HEAD_LEN, [] {
            log1p_range_reduction();
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x7fc0);               // result where u < 0
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG3, 0);    // r = -0.25 * m + Prgm1
            TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);  // m * m
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG3, 0);    // r = r * m + Prgm2
            TTI_SFPLE(0, p_sfpu::LREG1, p_sfpu::LCONST_0, 1 /*mod1*/);                     // u >= 0
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG3, 0);     // r = r * (m * m) + m
        });
    } else {
        TTI_REPLAY(0 /*start_idx*/, HEAD_LEN, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }
    TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // e as float
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x7f80);                 // +inf
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LREG3, p_sfpu::LREG5, 0);      // e * Prgm0 + r
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, LOG1P_ISUB_SET_CC_GTE0);            // bits(u) >= bits(inf)
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);                                  // result = u
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_EVEN,
        0,
        p_sfpu::LCONST_0,
        p_sfpu::LREG5,
        p_sfpu::LREG5,
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * D);
}

/// @tparam D First row; N = ITERATIONS.
template <int D, int N, bool is_fp32_dest_acc_en>
inline void log1p_rows() {
    if constexpr (D < N) {
        if constexpr (is_fp32_dest_acc_en) {
            log1p_fp32_row<D>();
        } else {
            log1p_bf16_row<D>();
        }
        log1p_rows<D + 1, N, is_fp32_dest_acc_en>();
    }
}

/**
 * @tparam APPROXIMATION_MODE Ignored
 * @tparam FAST_APPROX Ignored
 * @tparam is_fp32_dest_acc_en If true, DEST registers are fp32, and output does not need to be rounded to bfloat16
 * @tparam ITERATIONS Number of iterations for given face
 */
template <bool APPROXIMATION_MODE, bool FAST_APPROX, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_log1p() {
    if constexpr (ITERATIONS % 4 == 0) {
        // -4.0 and -0.25 stay in LREG6 and LREG7 for the whole call.
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0xc080);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0xbe80);
        log1p_rows<0, ITERATIONS, is_fp32_dest_acc_en>();
        // The rows address Dest by offset and do not move it. This leaves Dest ITERATIONS SFPU rows (2 * ITERATIONS
        // Dest rows) further on, where the dst_reg++ of the compiled loop below left it, so a caller that does not
        // reset Dest between calls sees the same state as before.
        log_advance_dst<ITERATIONS / 4>();
        return;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat result = calculate_log1p_fp32<is_fp32_dest_acc_en>(sfpi::dst_reg[0]);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/**
 * @tparam APPROXIMATION_MODE Ignored
 * @tparam FAST_APPROX Ignored
 * @tparam is_fp32_dest_acc_en If true, DEST registers are fp32, and output does not need to be rounded to bfloat16
 */
template <bool APPROXIMATION_MODE, bool FAST_APPROX, bool is_fp32_dest_acc_en>
inline void log1p_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    const float LOG_TWO = 0.693147182f;       // 0x1.62e430p-1
    const float TWO_TO_M23 = 1.19209290e-7f;  // 0x1.0p-23
    // e represents k << 23 rather than k, so pre-fold the 2^(-23) factor into
    // the constant used for the final exponent contribution.
    sfpi::vConstFloatPrgm0 = LOG_TWO * TWO_TO_M23;

    if constexpr (is_fp32_dest_acc_en) {
        // Stored separately because the tuned fp32 m^3 and m^4 coefficients are
        // no longer the shared exact 1/3 and -1/4 values used in the bf16 path.
        sfpi::vConstFloatPrgm1 = -0x1.00001ap-2f;
        sfpi::vConstFloatPrgm2 = 0x1.555572p-2f;
    } else {
        // Horner coefficients used by bf16 polynomial
        sfpi::vConstFloatPrgm1 = 0x1.744p-2f;
        sfpi::vConstFloatPrgm2 = -0x1.008p-1f;
    }
}

}  // namespace sfpu
}  // namespace ckernel
