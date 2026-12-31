// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"  // math::reset_counters, p_setrwc
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// silu(x) = x * sigmoid(x). Below x = -87.34, sigmoid(x) is subnormal. The SFPU flushes it to 0.
// The bf16 arm below avoids the flush in two steps.
//   1. It uses t = e^-|x|, which is in (0, 1] and never overflows.
//        silu(x) = x / (1 + t)           for x >= 0
//        silu(x) = (x * t) / (1 + t)     for x < 0
//   2. It works with tk = t * 2^32, which is a normal float until |x| = 109.5. The product x * t is (x * tk) * 2^-32.
//      That product is a normal float wherever silu(x) is one and 0 elsewhere.
constexpr int SILU_BF16_SHIFT = 32;
constexpr float SILU_BF16_UNSCALE = __builtin_ldexpf(1.0f, -SILU_BF16_SHIFT);  // 2^-32

// The bf16 arm computes these steps.
//   a. xl = -|x| * log2(e) + 127 + 32 - 0.5, clamped at 0. The 127 is the exponent bias and the 32 is the shift above.
//      For |x| > 110, xl is clamped to 0 and tk becomes 0.
//   b. k = round(xl) is the biased exponent of tk. The remainder u = xl - k is in [-0.5, 0.5].
//   c. 2^(k - 127) * p(u) is tk. p is a cubic and p(u) is close to -2^(u + 0.5) for u in [-0.5, 0.5]. The 0.5 is
//      there because the float-to-integer instruction of WH (SFPSTOCHRND) does not round to zero. The kernel rounds
//      to the nearest integer and p takes the 0.5 into account. setexp(p(u), k) is -tk and nx = -tk * 2^-32 - 1 = -(1 +
//      t) needs no sign change. exp_21f quadratic (relative error of 0.17 percent) is replaced by cubic (relative error
//      of 0.02 percent). The coefficients come from a minimax fit with c3 fixed to a bf16 value.
//   d. 1 / (1 + t) is a quadratic seed from the programmable constants of sigmoid_init and one Newton step. The divisor
//      is in [1, 2]. The reciprocal needs no scaling.
//   e. For x < 0, the numerator is (x * -tk) * -2^-32 = x * t. For x >= 0, numerator is x.
//
// The order of the statements is deliberate. WH has no interlock. When an instruction reads the result of a
// multiply-add in the very next slot, the compiler inserts an SFPNOP. A row is a chain of dependent multiply-adds. The
// statements are ordered so that independent work sits between the dependent ones: the load of the next row and its
// steps a, the constant loads, the predicated numerator and the increment of dst_reg. The steps a of the next row run
// in this trip. Therefore, xl is carried to the next trip. The last trip has no next row and loads its own row again,
// since the row after it lies past the face. Moving a statement makes the kernel slower.

// One row of the bf16 arm. xl is step a of this row; the result is step a of the next row. LAST is true for the
// last row of a call, which has no next row and loads its own row again. LAST is a template parameter so that the
// load address stays an immediate at any ITERATIONS.
template <bool LAST>
sfpi_inline sfpi::vFloat silu_bf16_row(
    sfpi::vFloat xl, const sfpi::vFloat log2e, const sfpi::vFloat c0, const sfpi::vFloat c1, const sfpi::vFloat c2) {
    // Steps b, c: k and tk
    sfpi::vSMag16 ik = sfpi::convert<sfpi::vSMag16>(xl, sfpi::RoundMode::Nearest);
    sfpi::vFloat kf = sfpi::convert<sfpi::vFloat>(ik, sfpi::RoundMode::Nearest);
    sfpi::vFloat f = xl - kf;
    sfpi::vFloat c3 = -0.0751953125f;
    sfpi::vFloat m1 = f * c3 + c2;
    sfpi::vFloat m = f * m1 + c1;
    sfpi::vFloat ureg = SILU_BF16_UNSCALE;
    sfpi::vFloat frac = f * m + c0;
    sfpi::vFloat x = sfpi::dst_reg[0];
    sfpi::vFloat tk = sfpi::setexp(frac, sfpi::as<sfpi::vInt>(ik));
    // Step c: nx = -(1 + t)
    sfpi::vFloat nx = tk * ureg + -1.0f;
    // Step e: numerator for x < 0
    v_if(x < 0.0f) {
        x = x * tk;
        x = x * -SILU_BF16_UNSCALE;
    }
    v_endif;
    // Step d: reciprocal with the load and the sign of the next row between its steps
    sfpi::vFloat y = sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm0 * nx;
    sfpi::dst_reg++;
    y = sfpi::vConstFloatPrgm2 + y * nx;
    sfpi::vFloat xa = sfpi::dst_reg[LAST ? sfpi::SFP_DESTREG_COUNT - 1 : 0];
    sfpi::vFloat t = 1.0f + nx * y;
    sfpi::vFloat na = sfpi::setsgn(xa, 1 /*sgn*/);
    y = y + y * t;
    // Step a for the next row
    sfpi::vFloat biasr = 126.5f + SILU_BF16_SHIFT;
    // Step e: result
    x = x * y;
    sfpi::vFloat xln = na * log2e + biasr;
    sfpi::vFloat rr = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    xln = sfpi::max(xln, 0.0f);
    sfpi::dst_reg[sfpi::SFP_DESTREG_COUNT - 1] = rr;
    return xln;
}

template <int ITERATIONS>
inline void calculate_silu_bf16_dest() {
    const sfpi::vFloat log2e = 1.4426950216293334961f;
    // p(u) = c0 + c1 * u + c2 * u^2 + c3 * u^3 is close to -2^(u + 0.5) for u in [-0.5, 0.5]. See step c above.
    const sfpi::vFloat c0 = -1.414361f, c1 = -0.9808972478f, c2 = -0.3419533968f;
    sfpi::vFloat xl;
    {
        sfpi::vFloat xa = sfpi::dst_reg[0];
        sfpi::vFloat na = sfpi::setsgn(xa, 1 /*sgn*/);
        xl = na * log2e + (126.5f + SILU_BF16_SHIFT);
        xl = sfpi::max(xl, 0.0f);
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS - 1; d++) {
        xl = silu_bf16_row<false>(xl, log2e, c0, c1, c2);
    }
    silu_bf16_row<true>(xl, log2e, c0, c1, c2);
}

// For fp32 arm, below x = -87.34, e^-x is larger than 2^126 and 1 / (1 + e^-x) is subnormal that flushes to 0,
// even if x * sigmoid(x) is a normal float until x = -91.9.
// For x < -88.72, e^-x also overflows. Four instructions after the exponent step avoid both. They act only on
// lanes where the biased exponent e of e^-x is at least 190, which means e^-x >= 2^63 and x <= -43.7.
// In those lanes:
//   1. e is lowered by 8. The kernel then computes e^-x * 2^-8, which is a normal float over the whole flush band.
//      Below the band the exact result is subnormal.
//   2. The reciprocal 1 / (e^-x * 2^-8 + 1) = 2^8 / (1 + e^-x) is a normal float for the whole range. Adding 1 does
//      not change e^-x * 2^-8 because it is larger than 2^55.
//   3. x is multiplied by 2^-8. Finally, (x * 2^-8) * (2^8 / (1 + e^-x)) is the unscaled product.
//
// Four more changes keep the stream short:
//   a. The divisor is built negated as -(1 + e^-x). The multiply-add gives the sign. One SFPSETEXP sets the exponent
//      of the divisor to 127. The scale factor of the reciprocal is +0.5 instead of -0.5 because the divisor is
//      already negated.
//   b. A trip handles two rows. The first row has x in LREG4 and the second row has x in LREG7. Each row loads the x of
//      the next row into the other register, which removes the copy of x. The second row of a trip is the same code
//      with LREG4 and LREG7 swapped. It is not recorded in the replay buffer. If ITERATIONS is odd, one row is left
//      after the last trip. The last row of a call has no next row and loads its own row again.
//   c. The polynomial for e^-f uses c2 = 0.5 and a c5 that fp16 holds exactly. Each of the two takes one SFPLOADI
//      instead of two. c3 and c4 are fitted for these two values. The error of the polynomial is 0.09 * 2^-24.
//   d. At the start of a call, the load of -ln2_hi sits between the first multiply and the rounding. An SFPNOP would
//      wait there otherwise.

// The replay buffer records the head of a row once and replays it. SILU_FP32_HEAD_LEN is the number of instructions in
// silu_fp32_row_head. Change it together with that function.
constexpr int SILU_FP32_HEAD_LEN = 14;

// Lanes with e >= SILU_FP32_SCALE_MIN_EXP get e lowered by SILU_FP32_SCALE_SHIFT and x multiplied by
// 2^-SILU_FP32_SCALE_SHIFT. SFPIADD takes a 12-bit 2's complement immediate. A negative value is masked with 0xFFF.
constexpr int SILU_FP32_SCALE_MIN_EXP = 190;
constexpr int SILU_FP32_SCALE_SHIFT = 8;

// One row of the fp32 kernel: CUR is the register that holds x of the row. NEXT is the register that receives x of the
// next row. A trip handles two rows. The first row has CUR = LREG4 and NEXT = LREG7 and the second row has them the
// other way round. The head is the first SILU_FP32_HEAD_LEN instructions of a row, the polynomial. The first row
// records them in the replay buffer once and replays them afterwards. The second row does not use the replay buffer.
template <int CUR, int NEXT>
sfpi_inline void silu_fp32_row_head() {
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG2, CUR, NEXT, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x15a5);
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, NEXT, p_sfpu::LREG1, 0);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_FLOATA, 0xa049);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, NEXT, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_USHORT, 0xac38);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_UPPER, 0x3d2a);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, NEXT, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_USHORT, 0xaa48);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_UPPER, 0xbe2a);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, NEXT, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(NEXT, sfpi::SFPLOADI_MOD0_FLOATB, 0x3f00);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, NEXT, p_sfpu::LREG0, 0);
    TTI_SFPABS(0, p_sfpu::LREG6, p_sfpu::LREG6, 0);
}

// last is true for the last row of a call, which has no next row and loads its own row again.
template <int CUR, int NEXT>
sfpi_inline void silu_fp32_row_rest(bool last) {
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_neg1, p_sfpu::LREG0, 0);
    TTI_SFPSETSGN(0, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFPIADD(4095, p_sfpu::LREG0, p_sfpu::LREG0, 5);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG6, 1);
    TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG5, 6);
    // Lanes with e >= SILU_FP32_SCALE_MIN_EXP: e -= SILU_FP32_SCALE_SHIFT and x *= 2^-SILU_FP32_SCALE_SHIFT
    TTI_SFPIADD((-SILU_FP32_SCALE_MIN_EXP) & 0xFFF, p_sfpu::LREG5, p_sfpu::LREG6, 9);
    TTI_SFPIADD((-SILU_FP32_SCALE_SHIFT) & 0xFFF, p_sfpu::LREG5, p_sfpu::LREG5, 5);
    TTI_SFPMULI((127 - SILU_FP32_SCALE_SHIFT) << 7, CUR, 0);  // 2^-SILU_FP32_SCALE_SHIFT as a bf16 immediate
    TTI_SFPENCC(3, p_sfpu::LREG0, p_sfpu::LREG0, 10);
    TTI_SFPIADD(4095, p_sfpu::LREG5, p_sfpu::LREG6, 9);
    TTI_SFPADDI(32640, p_sfpu::LREG0, 0);
    TTI_SFPIADD(3841, p_sfpu::LREG5, p_sfpu::LREG6, 1);
    TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPENCC(3, p_sfpu::LREG0, p_sfpu::LREG0, 10);
    // The negated divisor -(1 + e^-x) and its mantissa with exponent 127
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LCONST_neg1, p_sfpu::LREG0, 0);
    if (last) {
        TTI_SFPLOAD(NEXT, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    } else {
        TTI_SFPLOAD(NEXT, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 2);
    }
    TTI_SFPSETEXP(127, p_sfpu::LREG0, p_sfpu::LREG1, 1);
    TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG5, 0);
    TTI_SFPNOT(0, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPSETMAN(0, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, 0);
    TTI_SFPMULI(16128, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPMUL(p_sfpu::LREG3, NEXT, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG6, p_sfpu::LREG6, 7);
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0xbe8e);
    TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPMUL(CUR, p_sfpu::LREG0, p_sfpu::LCONST_0, CUR, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0xb5bf);
    TTI_SFPSTORE(CUR, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    TTI_INCRWC(0, 2, 0, 0);
}

// The head of a row that has CUR = LREG4: RECORD is true for the first row of a call which records the head.
// Every other row of that kind replays it.
template <bool RECORD>
sfpi_inline void silu_fp32_first_row_head() {
    if constexpr (RECORD) {
        TTI_REPLAY(0, SILU_FP32_HEAD_LEN, 1, 1);
        silu_fp32_row_head<p_sfpu::LREG4, p_sfpu::LREG7>();
    } else {
        TTI_REPLAY(0, SILU_FP32_HEAD_LEN, 0, 0);
    }
}

template <int ITERATIONS>
inline void calculate_silu_fp32_dest() {
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_USHORT, 0xaa3b);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, 0x3fb8);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
    // Loading -ln2_hi fills the wait for the multiply.
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, 0x7200);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, 0xbf31);
    TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG6, p_sfpu::LREG6, 7);
    TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0xbe8e);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0xb5bf);
    #pragma GCC unroll 1
    for (int d = 0; d + 1 < ITERATIONS; d += 2) {
        if (d == 0) {
            silu_fp32_first_row_head<true>();
        } else {
            silu_fp32_first_row_head<false>();
        }
        silu_fp32_row_rest<p_sfpu::LREG4, p_sfpu::LREG7>(false /*last*/);
        // The next row: x is already in place and needs no copy.
        silu_fp32_row_head<p_sfpu::LREG7, p_sfpu::LREG4>();
        silu_fp32_row_rest<p_sfpu::LREG7, p_sfpu::LREG4>(d + 2 == ITERATIONS);
    }
    if constexpr (ITERATIONS % 2 == 1) {
        // An odd count ends with one more row of the first kind.
        silu_fp32_first_row_head<ITERATIONS == 1>();
        silu_fp32_row_rest<p_sfpu::LREG4, p_sfpu::LREG7>(true /*last*/);
    }
}

template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_silu() {
    if constexpr (is_fp32_dest_acc_en) {
        calculate_silu_fp32_dest<ITERATIONS>();
    } else {
        calculate_silu_bf16_dest<ITERATIONS>();
    }
}

template <bool APPROXIMATION_MODE>
inline void silu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // Both arms read the reciprocal seed that sigmoid_init loads into the programmable constants LREG12 to LREG14.
    // They need the non-approx sigmoid_init regardless of APPROXIMATION_MODE.
    sigmoid_init<false>();
}

}  // namespace ckernel::sfpu
