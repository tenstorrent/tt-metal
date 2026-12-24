// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_log.h, which carries this notice:
//
// The log(x) code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2023, Norbert Juffa
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
// this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! Digamma, the derivative of the logarithm of the gamma function, of a float tile (ckernel_sfpu_digamma.h): a
//! rational function fitted on [0.01, 102], and the asymptotic series above that range. Of the C++ header's two
//! fits this is the one of degree 6 over degree 5 on one segment, which is the one compiled unless the build
//! defines `INP_FLOAT32`.
//!
//! The kernel builds on a function of each of three other C++ headers. They are here as local copies, to be
//! replaced by those headers' own ports: the rational function's evaluation (ckernel_sfpu_piecewise_rational.h's
//! piecewise_rational_eval, `piecewise_rational_eval`), the reciprocal with two Newton-Raphson steps
//! (ckernel_sfpu_recip.h's sfpu_reciprocal_iter, `reciprocal_iter`) and the natural logarithm that owns no
//! programmable constant (ckernel_sfpu_log.h's _calculate_log_body_no_init_, `log_body_no_init`).
//!
//! The entry point is not inlined: the frame calls an operation from two places (the whole tile, a face at a time),
//! and inlined there the kernel would be in the image twice.
//!
//! The compiled kernel has no SFPNOP. Where an instruction reads the result of the SFPMAD before it, Blackhole holds
//! it back a cycle by itself, and none of the readers it misses (SFPSWAP is one) does so here.
use super::*;
use crate::llk::kernels::math_common;

const TWO: u32 = 0x4000_0000; // 2.0

// As BF16.
const HALF: u32 = 0x3f00; // 0.5
const NEG_ZERO: u32 = 0x8000; // -0.0
const INF: u32 = 0x7f80; // +infinity
const NEG_INF: u32 = 0xff80; // -infinity

/// The upper end of the rational function's range, as BF16 (DIGAMMA_LUT's second entry): above it the asymptotic
/// series takes over.
const RANGE_HI: u32 = 0x42cc; // 102.0

// The rational function P(x) / Q(x) (DIGAMMA_LUT, the fit of degree 6 over degree 5): the numerator's coefficients
// A0 to A6 and the denominator's B1 to B5, by ascending degree. B0 is 1.0.
const NUM_A0: u32 = 0xc8a4_e0fd; // -3.3767190625e+05
const NUM_A1: u32 = 0xc913_2f68; // -6.0287050000e+05
const NUM_A2: u32 = 0x4852_487b; // 2.1532992188e+05
const NUM_A3: u32 = 0x4850_f823; // 2.1398454688e+05
const NUM_A4: u32 = 0x4698_51bc; // 1.9496867188e+04
const NUM_A5: u32 = 0x4378_7890; // 2.4847094727e+02
const NUM_A6: u32 = 0x3db2_7c7f; // 8.7151519954e-02
const DEN_B1: u32 = 0x48a4_d830; // 3.3760150000e+05
const DEN_B2: u32 = 0x48c7_ab56; // 4.0892268750e+05
const DEN_B3: u32 = 0x47c2_dfdc; // 9.9775718750e+04
const DEN_B4: u32 = 0x45a0_252f; // 5.1246479492e+03
const DEN_B5: u32 = 0x4225_67d3; // 4.1351390839e+01

// The asymptotic series, ln(x) - 1/(2x) - (1/x^2) (1/12 - (1/x^2) / 120).
const BERN_1_12: u32 = 0x3daa_aaab; // 0.0833333333
const BERN_1_120: u32 = 0x3c08_8888; // 0.0083333333

/// The biased FP32 exponent of 1.0 (FP32_EXP_BIAS): a value with its exponent set to it is in [1, 2).
const FP32_EXP_BIAS: u32 = 127;

// ln(x) on [1, 2] as the cubic x (x (x A - B) + C) - D, and the ln 2 the exponent is multiplied by (LogPolyNoInit).
// B and D are loaded negated, to be added.
const LOG_LN2: u32 = 0x3f31_5ffe; // 0.692871
const LOG_A: u32 = 0x3e11_1cd0; // 0x2.44734p-4
const LOG_NEG_B: u32 = 0xbf5e_712a; // -0xd.e712ap-4
const LOG_C: u32 = 0x4013_d4e2; // 0x2.4f5388p+0
const LOG_NEG_D: u32 = 0xbfca_94c9; // -0x1.952992p+0

/// -255 as SFPIADD's 12-bit immediate: 255 is the exponent field of an infinity and of a NaN.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg `Y` takes the reciprocal of LReg `X`: SFPARECIP's approximation, improved by two Newton-Raphson steps
/// (ckernel_sfpu_recip.h's sfpu_reciprocal_iter with `max_iter` 2, in its form for any input). It reads 2.0 from
/// programmable constant 0 (sfpu_reciprocal_init).
///
/// A step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where
/// the input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the first step's
/// input, the approximation (an infinity or a zero). The first step is made in every lane, into `Y1`, and the
/// second in the lanes where `t < 0`.
///
/// The other LRegs are the compiler's choice, by what the caller still needs after the call: `T` holds `t`, `Y1`
/// the first step's -0.0 and then its result, `NEG_T` the second step's `-t` (the input's LReg where the caller is
/// done with the input, else `T`), and `ZERO2` the second step's -0.0. `nested` says the call is inside a `v_if` of
/// the caller's: the lane flags are then saved around the compare (SFPPUSHC, SFPPOPC), where otherwise all lanes are
/// made active again after it.
#[inline(always)]
fn reciprocal_iter<const X: u32, const Y: u32, const T: u32, const Y1: u32, const NEG_T: u32, const ZERO2: u32>(
    nested: bool,
) {
    tti!(SfpARecip { src: X, dest: Y, mode: RecipMode::Recip });
    tti!(SfpMad { a: X, b: Y, c: LREG_PRGM0, dest: T, mode: MAD_NEGATE_C });
    tti!(SfpLoadI { lreg: Y1, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: T, b: Y, c: Y1, dest: Y1, mode: MAD_NEGATE_A });
    if nested {
        tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 });
    }
    // Lanes where `t < 0`: the compare is issued here, between the SFPMAD and the first reader of its result.
    tti!(SfpGt { imm: 0, src: T, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // The second step's `-t`, as `2 - x * y1`.
    tti!(SfpMad { a: X, b: Y1, c: LREG_PRGM0, dest: NEG_T, mode: MAD_NEGATE_A });
    tti!(SfpLoadI { lreg: ZERO2, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: Y1, b: NEG_T, c: ZERO2, dest: Y, mode: MAD_NONE });
    if nested {
        tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 });
    } else {
        tti!(ALL_LANES);
    }
}

/// A step of Horner's rule on the x in LReg 0: `$sum = $sum * x + $coefficient`, the coefficient through LReg 3.
macro_rules! horner_step {
    ($sum:expr, $coefficient:expr) => {
        load_fp32!(3, $coefficient);
        tti!(SfpMad { a: $sum, b: 0, c: 3, dest: $sum, mode: MAD_NONE });
    };
}

/// LReg 1 takes P(x) / Q(x) for the x in LReg 0, which it keeps (ckernel_sfpu_piecewise_rational.h's
/// piecewise_rational_eval on DIGAMMA_LUT: numerator of degree 6, denominator of degree 5, one segment, the precise
/// reciprocal). The two polynomials are evaluated by Horner's rule a step of each in turn
/// (piecewise_rational_eval_numer_denom), so that no step waits for the one before it. LReg 2 to 5 are used on the
/// way.
#[inline(always)]
fn piecewise_rational_eval() {
    const NUMERATOR: u32 = 1;
    const DENOMINATOR: u32 = 2;
    load_fp32!(NUMERATOR, NUM_A6);
    load_fp32!(DENOMINATOR, DEN_B5);
    // The numerator is a degree higher: a step of its own first.
    horner_step!(NUMERATOR, NUM_A5);
    horner_step!(NUMERATOR, NUM_A4);
    horner_step!(DENOMINATOR, DEN_B4);
    horner_step!(NUMERATOR, NUM_A3);
    horner_step!(DENOMINATOR, DEN_B3);
    horner_step!(NUMERATOR, NUM_A2);
    horner_step!(DENOMINATOR, DEN_B2);
    horner_step!(NUMERATOR, NUM_A1);
    horner_step!(DENOMINATOR, DEN_B1);
    horner_step!(NUMERATOR, NUM_A0);
    // B0 is 1.0, which the compiler reads from its constant LReg.
    tti!(SfpMad { a: DENOMINATOR, b: 0, c: LREG_ONE, dest: DENOMINATOR, mode: MAD_NONE });
    // 1 / Q(x) into LReg 3. Nothing reads Q(x) after it, so the second step's `-t` takes its LReg.
    reciprocal_iter::<DENOMINATOR, 3, 5, 4, DENOMINATOR, 5>(false);
    tti!(SfpMul { a: NUMERATOR, b: 3, c: LREG_ZERO, dest: NUMERATOR, mode: MAD_NONE });
}

/// LReg 3 takes the natural logarithm of LReg 0, inside a `v_if` of the caller's (ckernel_sfpu_log.h's
/// _calculate_log_body_no_init_, the instance with every constant loaded where it is used): the cubic on the
/// mantissa, plus the exponent times ln 2, and -infinity where the input is zero. The zero test is of the bits, so
/// -0.0 is not selected. LReg 6 holds the mantissa and then the cubic, and LReg 7 a constant on its way.
#[inline(always)]
fn log_body_no_init() {
    const BASE: u32 = 0;
    const LOG: u32 = 3;
    const X: u32 = 6;
    const T: u32 = 7;
    // x: the input with the exponent of 1.0, a value in [1, 2).
    tti!(SfpSetExp { imm: FP32_EXP_BIAS, src: BASE, dest: X, mode: SETEXP_IMM });
    // x * (x * (x * A - B) + C) - D, the last step into x's LReg.
    load_fp32!(LOG, LOG_A);
    load_fp32!(T, LOG_NEG_B);
    tti!(SfpMad { a: X, b: LOG, c: T, dest: LOG, mode: MAD_NONE });
    load_fp32!(T, LOG_C);
    tti!(SfpMad { a: X, b: LOG, c: T, dest: LOG, mode: MAD_NONE });
    load_fp32!(T, LOG_NEG_D);
    tti!(SfpMad { a: X, b: LOG, c: T, dest: X, mode: MAD_NONE });
    // The input's exponent as a float: a two's complement integer, to sign-magnitude, to FP32.
    tti!(SfpExExp { imm: 0, src: BASE, dest: LOG, mode: SFPEXEXP_DEBIAS });
    tti!(SfpCast { src: LOG, dest: LOG, mode: SFPCAST_INT32_SM32 });
    tti!(SfpCast { src: LOG, dest: LOG, mode: SFPCAST_SM32_TO_FP32_RNE });
    // exponent * ln 2 + the cubic.
    load_fp32!(T, LOG_LN2);
    tti!(SfpMad { a: LOG, b: T, c: X, dest: LOG, mode: MAD_NONE });
    // ln(0) = -infinity, with the caller's lane flags saved around the test.
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 });
    tti!(SfpSetCc { imm: 0, src: BASE, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpLoadI { lreg: LOG, format: ImmFormat::Bf16, imm: NEG_INF });
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 });
}

/// The row counters to zero, and 2.0 for the reciprocal's Newton-Raphson steps (digamma_init, whose
/// sfpu_reciprocal_init programs that one constant on Blackhole). Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, TWO);
}

/// `iterations` vectors to their digamma (calculate_digamma): the rational function, and where `x > 102` the
/// asymptotic series `ln(x) - 1/(2x) - (1/x^2) (1/12 - (1/x^2) / 120)`, with +infinity for an infinite x. Needs
/// `init`.
#[inline(never)]
pub fn calculate(iterations: u32) {
    const X: u32 = 0;
    const RESULT: u32 = 1;
    const INV_X: u32 = 2;
    const LOG: u32 = 3;
    const BERN: u32 = 4;
    const INV_X2: u32 = 5;
    for _ in 0..iterations {
        tti!(dst_load(X, 0));
        piecewise_rational_eval();
        // The lanes where x > 102, to the end of the vector's work.
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: RANGE_HI });
        tti!(SfpGt { imm: 0, src: 2, dest: X, mode: SFPCMP_SET_CC });
        // 1 / x. The logarithm reads x after it, so the second step's `-t` takes `t`'s LReg.
        reciprocal_iter::<X, INV_X, 4, 3, 4, 5>(true);
        tti!(SfpMul { a: INV_X, b: INV_X, c: LREG_ZERO, dest: INV_X2, mode: MAD_NONE });
        // 1/12 - (1/x^2) * (1/120), as a product negated and added.
        load_fp32!(3, BERN_1_12);
        load_fp32!(BERN, BERN_1_120);
        tti!(SfpMad { a: INV_X2, b: BERN, c: 3, dest: BERN, mode: MAD_NEGATE_A });
        log_body_no_init();
        // ln(x) - (1/x) * 0.5, and then less (1/x^2) * the series' factor.
        tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: HALF });
        tti!(SfpMad { a: INV_X, b: 6, c: LOG, dest: INV_X, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: INV_X2, b: BERN, c: INV_X, dest: RESULT, mode: MAD_NEGATE_A });
        // +infinity where x is infinite (sfpi's `is_inf`): of the lanes still flagged, those where x's exponent
        // field is 255, as the sign of `exponent - 255`, and its mantissa is zero. LReg 2 takes the exponent and
        // LReg 0 the mantissa, in place of x. This `v_if` closes the outer one, so it saves no flags, and one
        // SFPENCC ends both.
        tti!(SfpExExp { imm: 0, src: X, dest: 2, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 2, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpExMan { imm: 0, src: X, dest: X, mode: SFPEXMAN_PAD9 });
        tti!(SfpSetCc { imm: 0, src: X, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpLoadI { lreg: RESULT, format: ImmFormat::Bf16, imm: INF });
        tti!(ALL_LANES);
        tti!(dst_store(RESULT, 0));
        tti!(NEXT_VECTOR);
    }
}
