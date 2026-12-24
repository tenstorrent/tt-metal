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

//! The logarithm of the gamma function of a float tile, by Stirling's series (ckernel_sfpu_lgamma.h). Of the C++
//! header's set this is calculate_lgamma_stirling with its init. calculate_lgamma_adjusted, which finishes the
//! reflection of the arguments below 0.5 from three tiles, and calculate_lgamma_stirling_fp32 are not here.
//!
//! The kernel builds on a function of each of two other C++ headers. They are here as local copies, to be replaced
//! by those headers' own ports: the natural logarithm that owns no programmable constant (ckernel_sfpu_log.h's
//! _calculate_log_body_no_init_, `log_body_no_init`) and the reciprocal with two Newton-Raphson steps
//! (ckernel_sfpu_recip.h's sfpu_reciprocal_iter, `reciprocal_iter`).
//!
//! The C++ kernel is a template on the Dst width, and the compiler numbers the LRegs of the two instances
//! differently. So the kernel here is a function generic over the same switch and over the LRegs that move, with
//! one entry point that picks the instance at run time. The entry point is not inlined: the frame calls an operation
//! from two places (the whole tile, a face at a time), and inlined there the kernel would be in the image twice.
//!
//! The compiled kernel has no SFPNOP. Where an instruction reads the result of the SFPMAD before it, Blackhole holds
//! it back a cycle by itself, and none of the readers it misses (SFPSWAP is one) does so here.
use super::*;
use crate::llk::kernels::math_common;

const TWO: u32 = 0x4000_0000; // 2.0

// As BF16.
const HALF: u32 = 0x3f00; // 0.5
const NEG_HALF: u32 = 0xbf00; // -0.5
const NEG_ZERO: u32 = 0x8000; // -0.0
const NEG_INF: u32 = 0xff80; // -infinity

const LOG_SQRT_2PI: u32 = 0x3f6b_3f8e; // 0.9189385, ln(sqrt(2 pi))

// The Bernoulli correction of Stirling's series, (1/z) (R0 + R1 / z^2).
const R0: u32 = 0x3daa_aaab; // 0.0833333333, 1/12
const R1: u32 = 0xbb36_0b60; // -0.0027777777, -1/360

/// The biased FP32 exponent of 1.0 (FP32_EXP_BIAS): a value with its exponent set to it is in [1, 2).
const FP32_EXP_BIAS: u32 = 127;

// ln(x) on [1, 2] as the cubic x (x (x A - B) + C) - D, and the ln 2 the exponent is multiplied by (LogPolyNoInit).
// B is loaded negated, to be added.
const LOG_LN2: u32 = 0x3f31_5ffe; // 0.692871
const LOG_A: u32 = 0x3e11_1cd0; // 0x2.44734p-4
const LOG_NEG_B: u32 = 0xbf5e_712a; // -0xd.e712ap-4
const LOG_C: u32 = 0x4013_d4e2; // 0x2.4f5388p+0
const LOG_D: u32 = 0x3fca_94c9; // 0x1.952992p+0

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg `lreg` rounded to the nearest BF16 in place (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`), ahead
/// of a store to a 16-bit Dst. A float conversion does not read `b`; the compiler names the constant zero there.
const fn to_bf16_nearest(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

/// LReg 0 takes the natural logarithm of LReg `BASE` (ckernel_sfpu_log.h's _calculate_log_body_no_init_, the
/// instance whose caller holds ln 2 and D in LRegs, here `LN2` and `D`): the cubic on the mantissa, plus the
/// exponent times ln 2, and -infinity where the input is zero. The zero test is of the bits, so -0.0 is not
/// selected. LReg `X` holds the mantissa and then the cubic, and `T` a coefficient on its way.
#[inline(always)]
fn log_body_no_init<const BASE: u32, const X: u32, const T: u32, const LN2: u32, const D: u32>() {
    // x: the input with the exponent of 1.0, a value in [1, 2).
    tti!(SfpSetExp { imm: FP32_EXP_BIAS, src: BASE, dest: X, mode: SETEXP_IMM });
    // x * (x * (x * A - B) + C) - D, the last step into x's LReg.
    load_fp32!(0, LOG_A);
    load_fp32!(T, LOG_NEG_B);
    tti!(SfpMad { a: X, b: 0, c: T, dest: 0, mode: MAD_NONE });
    load_fp32!(T, LOG_C);
    tti!(SfpMad { a: X, b: 0, c: T, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: X, b: 0, c: D, dest: X, mode: MAD_NEGATE_C });
    // The input's exponent as a float: a two's complement integer, to sign-magnitude, to FP32.
    tti!(SfpExExp { imm: 0, src: BASE, dest: 0, mode: SFPEXEXP_DEBIAS });
    tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_INT32_SM32 });
    tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
    // exponent * ln 2 + the cubic.
    tti!(SfpMad { a: 0, b: LN2, c: X, dest: 0, mode: MAD_NONE });
    // ln(0) = -infinity.
    tti!(SfpSetCc { imm: 0, src: BASE, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NEG_INF });
    tti!(ALL_LANES);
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

/// The row counters to zero, and 2.0 for the reciprocal's Newton-Raphson steps (lgamma_stirling_init). Follows the
/// frame's `init`.
pub fn stirling_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, TWO);
}

/// `iterations` vectors to Stirling's approximation of lgamma (calculate_lgamma_stirling), for `z = x`, or
/// `z = 1 - x` where `x < 0.5`: `(z - 0.5) ln(z) - z + ln(sqrt(2 pi)) + (1/z) (1/12 - 1/(360 z^2))`, and 0 where x
/// is 1 or 2. For `x < 0.5` this is lgamma(1 - x): the reflection is finished by calculate_lgamma_adjusted. With a
/// 16-bit Dst the result is rounded to BF16. Needs `stirling_init`.
#[inline(never)]
pub fn stirling(iterations: u32, is_fp32_dest_acc_en: bool) {
    if is_fp32_dest_acc_en {
        calculate_stirling::<true, 4, 3, 5, 6, 7>(iterations);
    } else {
        calculate_stirling::<false, 7, 6, 3, 4, 5>(iterations);
    }
}

/// calculate_lgamma_stirling for one Dst width. `LN2` and `D` hold the logarithm's two constants for the whole call,
/// `RES` holds `z - 0.5` and then the series' base, and `S` and `T` are temporaries. LReg 2 holds x, LReg 1 z and
/// then `1 / z^2`, and LReg 0 the logarithm, the reciprocal and then the result.
fn calculate_stirling<const FP32: bool, const LN2: u32, const D: u32, const RES: u32, const S: u32, const T: u32>(
    iterations: u32,
) {
    const IN: u32 = 2;
    const Z: u32 = 1;
    load_fp32!(LN2, LOG_LN2);
    load_fp32!(D, LOG_D);
    for _ in 0..iterations {
        tti!(dst_load(IN, 0));
        // z = x, and in the lanes where 0.5 > x: z = 1 - x, as an add with the product negated, -(1 * x) + 1.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: HALF });
        tti!(SfpGt { imm: 0, src: IN, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: IN, dest: Z, mode: MOV_ALL_LANES });
        tti!(SfpAdd { a: LREG_ONE, b: IN, c: LREG_ONE, dest: Z, mode: MAD_NEGATE_A });
        tti!(ALL_LANES);
        // (z - 0.5) * ln(z) - z + ln(sqrt(2 pi))
        tti!(SfpMov { src: Z, dest: RES, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: NEG_HALF, dest: RES, mode: MAD_NONE });
        log_body_no_init::<Z, S, T, LN2, D>();
        tti!(SfpMad { a: RES, b: 0, c: Z, dest: RES, mode: MAD_NEGATE_C });
        load_fp32!(0, LOG_SQRT_2PI);
        tti!(SfpAdd { a: LREG_ONE, b: RES, c: 0, dest: RES, mode: MAD_NONE });
        // 1 / z into LReg 0. Nothing reads z after it, so the second step's `-t` takes z's LReg.
        reciprocal_iter::<Z, 0, T, S, Z, T>(false);
        // The correction, (1/z) * (R0 + (1/z)^2 * R1), added to the base.
        tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        load_fp32!(S, R1);
        load_fp32!(T, R0);
        tti!(SfpMad { a: 1, b: S, c: T, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: RES, dest: 0, mode: MAD_NONE });
        // 0 where x is 1 or 2. Each test is of the bits, as an integer difference; the second is made in the lanes
        // the first leaves (x != 1), and the lanes left by both (x != 2 as well) are then exchanged for the others.
        tti!(SfpMov { src: LREG_ONE, dest: 1, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: IN, dest: 1, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_NE0 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: TWO >> 16 });
        tti!(SfpIAdd { imm: 0, src: IN, dest: 1, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_NE0 });
        tti!(SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        if !FP32 {
            tti!(to_bf16_nearest(0));
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
