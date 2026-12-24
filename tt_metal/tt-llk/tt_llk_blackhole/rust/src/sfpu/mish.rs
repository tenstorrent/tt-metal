// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_exp.h, which carries this notice:
//
// The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2021, Norbert Juffa
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Mish of a float tile, `x * tanh(ln(1 + e^x))` (ckernel_sfpu_mish.h).
//!
//! With `u = e^x`, `tanh(ln(1 + u))` is `u (u + 2) / d`, which is also `1 - 2 / d`, where `d = (1 + u)^2 + 1`. The
//! kernel takes the second form for `x >= 0`, which keeps the error of the reciprocal of `d` from growing with `x`,
//! and the first below zero, where the second would cancel. From 8 up the result is `x` itself.
//!
//! Of the C++ kernel's forms this has the two exact ones, which differ in their exponential and in the Newton-Raphson
//! steps of their reciprocal: one for a 32-bit Dst and one for a 16-bit Dst. The two approximate ones
//! (`APPROXIMATION_MODE`) are not here.
//!
//! The exponentials and the reciprocal are other headers' functions (ckernel_sfpu_exp.h, ckernel_sfpu_recip.h),
//! which the C++ kernel has inlined. This file has its own copies of them, with the registers the compiler gives
//! them in calculate_mish.
use super::*;
use crate::llk::kernels::math_common;

/// `x` from which the result is `x` itself (calculate_mish's SAT_HI), as BF16.
const SAT_HI: u32 = 0x4100; // 8.0

/// 2.0: the constant of a Newton-Raphson step of the reciprocal, `y * (2 - x * y)`, and the same as BF16.
const TWO: u32 = 0x4000_0000;
const TWO_BF16: u32 = 0x4000;

/// -0.0, as BF16.
const NEG_ZERO_BF16: u32 = 0x8000;

/// 1/ln 2: EXP_21F_ONE_LN2 of the 16-bit form's exponential and EXP_FP32_LOG2E of the 32-bit form's.
const ONE_LN2: u32 = 0x3fb8_aa3b; // 1.4426950

/// exp_21f: the bias of xlog2 and its upper bound, as BF16, and the coefficients of the polynomial for `2^fraction`
/// (EXP_21F_C0 to C2).
const EXP_21F_BIAS_BF16: u32 = 0x42fe; // 127.0
const EXP_21F_XLOG2_MAX_BF16: u32 = 0x437f; // 255.0
const EXP_21F_C0: u32 = 0x3f80_3885; // 1.0017248
const EXP_21F_C1: u32 = 0x33a8_5ada; // 7.839635e-8
const EXP_21F_C2: u32 = 0x27ac_a418; // 4.791750e-15

/// The 32-bit exponential: -ln 2 in two parts (EXP_FP32_NEG_LN2_HI, and the low part), and the polynomial's
/// coefficients from the highest down to the one before the two ones (EXP_FP32_P0, exact as FP16, EXP_FP32_P1, and
/// the next three).
const EXP_FP32_NEG_LN2_HI: u32 = 0xbf31_7200; // -6.93145752e-1
const EXP_FP32_NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6
const EXP_FP32_P0_FP16: u32 = 0x15a5; // 1.37805939e-3
const EXP_FP32_P1: u32 = 0x3c09_2f6e; // 8.37312452e-3
const EXP_FP32_C2: u32 = 0x3d2a_adad; // 4.16695364e-2
const EXP_FP32_C3: u32 = 0x3e2a_aa28; // 1.66664720e-1
const EXP_FP32_C4: u32 = 0x3eff_fffb; // 4.99999851e-1

/// +infinity as SFPMULI's BF16 immediate.
const INF_BF16: u32 = 0x7f80;

/// -255 and -1 as SFPIADD's 12-bit immediate.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;

/// The lane flags and enables kept on the flag stack while a nested `v_if` narrows them, and taken back at its
/// `v_endif`; and the lanes a compare left out, in place of the ones it picked (sfpi's `v_else`).
const SAVE_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 };
const RESTORE_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 };
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };

/// LReg `$lreg` takes the FP32 value of bit pattern `$bits`, the way sfpi loads a constant that is exact in neither
/// 16-bit format: the low half, then the high half.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg `$r`, an FP32 value, rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`),
/// for a store that truncates to 16 bits.
macro_rules! convert_to_bf16 {
    ($r:expr) => {
        // The float conversions take no second operand: the compiler fills `b` with LReg 9.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $r,
            dest: $r,
            mode: STOCH_FP32_TO_BF16
        });
    };
}

/// LReg `y` takes the reciprocal of LReg `x`, in the lanes flagged: SFPARECIP's approximation, improved by
/// `max_iter` Newton-Raphson steps, 1 or 2 (sfpu_reciprocal_iter of ckernel_sfpu_recip.h, in its form for any input
/// and as it stands inside a `v_if`: its own `v_if` saves and restores the lane flags). A step reads 2.0 in
/// `LREG_PRGM0`. `x` does not keep the input, and the other LRegs named are used on the way.
///
/// A step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where
/// the input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the approximation
/// (an infinity or a zero).
macro_rules! reciprocal_iter {
    (max_iter: 2, x: $x:expr, y: $y:expr, t: $t:expr, y1: $y1:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $t, mode: MAD_NEGATE_C });
        // The -0.0 of the first step's `- 0.0`; the step's result takes its LReg.
        tti!(SfpLoadI { lreg: $y1, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        // The first step is made in every lane flagged, into `y1`.
        tti!(SfpMad { a: $t, b: $y, c: $y1, dest: $y1, mode: MAD_NEGATE_A });
        // The second in the lanes where `t < 0`, as `0 > t`.
        tti!(SAVE_LANES);
        tti!(SfpGt { imm: 0, src: $t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // Its `-t`, as `2 - x * y1`, in the input's LReg.
        tti!(SfpMad { a: $x, b: $y1, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_A });
        // Its -0.0, in the LReg the first `t` leaves free.
        tti!(SfpLoadI { lreg: $t, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: $y1, b: $x, c: $t, dest: $y, mode: MAD_NONE });
        tti!(RESTORE_LANES);
    };
    (max_iter: 1, x: $x:expr, y: $y:expr, neg_zero: $neg_zero:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        // `t` takes the input's LReg.
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_C });
        // The step is made in the lanes where `t < 0`, as `0 > t`.
        tti!(SAVE_LANES);
        tti!(SfpGt { imm: 0, src: $x, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: $neg_zero, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: $x, b: $y, c: $neg_zero, dest: $y, mode: MAD_NEGATE_A });
        tti!(RESTORE_LANES);
    };
}

/// The row counters to zero, and the constants `calculate` reads: 2.0 for the reciprocal's Newton-Raphson steps
/// (sfpu_reciprocal_init, which the approximate forms do without) and 1/ln 2 for the exponential
/// (_init_exp_hoisted_prgm_consts_) (mish_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    if !approximation_mode {
        set_prgm_float(LREG_PRGM0, TWO);
    }
    set_prgm_float(LREG_PRGM1, ONE_LN2);
}

/// One of the kernel's forms: the LRegs its values are in, which are the compiler's choice and differ between the
/// forms, and the parts the C++ kernel picks by its template arguments.
trait Form {
    /// Whether the result stays FP32. If not it is rounded to BF16, and so is the exponential.
    const IS_FP32_DEST_ACC_EN: bool;
    /// `x`, the vector loaded.
    const X: u32;
    /// `u = e^x`; in the lanes with `x < 0`, then `u (u + 2)` and that over the denominator.
    const U: u32;
    /// `1 + u`, then the denominator `d = (1 + u)^2 + 1`.
    const DENOM: u32;
    /// `1 / d`.
    const INV_DENOM: u32;
    /// What `x` is multiplied by in the lanes with `x >= 0`, `1 - 2 / d`; `u + 2` in the others.
    const FACTOR: u32;
    /// The result.
    const RESULT: u32;

    /// The constants of the form's exponential that stay in LRegs for the whole call.
    fn load_exp_constants();
    /// `U` takes `e^X`, in the lanes flagged.
    fn exp();
    /// `INV_DENOM` takes `1 / DENOM`, in the lanes flagged. `DENOM` does not keep its value.
    fn reciprocal();
}

/// The exact form for a 32-bit Dst: the exponential after N. Juffa, and a reciprocal of two Newton-Raphson steps.
struct ExactFp32;

impl Form for ExactFp32 {
    const IS_FP32_DEST_ACC_EN: bool = true;
    // `exp_fp32_accurate` reads LReg 3 and leaves its result in LReg 0.
    const X: u32 = 3;
    const U: u32 = 0;
    const DENOM: u32 = 1;
    const INV_DENOM: u32 = 2;
    const FACTOR: u32 = 6;
    // The denominator's LReg, free once the reciprocal is done.
    const RESULT: u32 = 1;

    /// The high part of -ln 2 in LReg 5 and the polynomial's first coefficient in LReg 4. The exponential's other
    /// constants are loaded for every vector, as in the C++ kernel, whose values leave no LReg for them.
    #[inline(always)]
    fn load_exp_constants() {
        load_fp32!(5, EXP_FP32_NEG_LN2_HI);
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Fp16, imm: EXP_FP32_P0_FP16 });
    }

    #[inline(always)]
    fn exp() {
        exp_fp32_accurate();
    }

    #[inline(always)]
    fn reciprocal() {
        reciprocal_iter!(max_iter: 2, x: Self::DENOM, y: Self::INV_DENOM, t: 7, y1: 6);
    }
}

/// The exact form for a 16-bit Dst: the exp_21f exponential, and a reciprocal of one Newton-Raphson step.
struct ExactBf16;

impl Form for ExactBf16 {
    const IS_FP32_DEST_ACC_EN: bool = false;
    // `exp_21f_bf16` reads LReg 1 and leaves its result in LReg 5.
    const X: u32 = 1;
    const U: u32 = 5;
    const DENOM: u32 = 0;
    const INV_DENOM: u32 = 6;
    const FACTOR: u32 = 7;
    // The denominator's LReg, free once the reciprocal is done.
    const RESULT: u32 = 0;

    /// The polynomial's coefficients: c0 in LReg 4, c1 in LReg 3 and c2 in LReg 2.
    #[inline(always)]
    fn load_exp_constants() {
        load_fp32!(4, EXP_21F_C0);
        load_fp32!(3, EXP_21F_C1);
        load_fp32!(2, EXP_21F_C2);
    }

    #[inline(always)]
    fn exp() {
        exp_21f_bf16(Self::IS_FP32_DEST_ACC_EN);
    }

    #[inline(always)]
    fn reciprocal() {
        reciprocal_iter!(max_iter: 1, x: Self::DENOM, y: Self::INV_DENOM, neg_zero: 7);
    }
}

/// LReg 0 takes `e^a` of LReg 3, in FP32, in the lanes flagged (_sfpu_exp_fp32_accurate_ of ckernel_sfpu_exp.h with
/// its guards, the way _sfpu_exp_fp32_accurate_prgm_ calls it: 1/ln 2 in `LREG_PRGM1`, and the high part of -ln 2
/// and the first coefficient in LReg 5 and 4, where the caller loads them once). A NaN gives NaN, +infinity itself,
/// and -infinity zero. LReg 3 keeps `a`; LReg 1, 2, 6 and 7 are used on the way.
///
/// With `j` the integer nearest to `a / ln 2` and `f = a - j ln 2`, `e^a = 2^j e^f`, and `e^f` is a polynomial in
/// `f`.
#[inline(always)]
fn exp_fp32_accurate() {
    const A: u32 = 3;
    const NEG_LN2_HI: u32 = 5;
    const P0: u32 = 4;
    // LReg 0 = a / ln 2, then that rounded to an integer, `j`, as a sign-magnitude integer of 16 bits; LReg 6 = j as
    // a float.
    tti!(SfpMul { a: LREG_PRGM1, b: A, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpStochRnd {
        rounding: Rounding::Nearest,
        imm: 0,
        b: LREG_ZERO,
        src: 0,
        dest: 0,
        mode: STOCH_FP32_TO_SMAG16
    });
    tti!(SfpCast { src: 0, dest: 6, mode: SFPCAST_SM32_TO_FP32_RNE });
    // f = a - j ln 2, ln 2 in two parts: into LReg 1 with the high part, into LReg 2 with the low one.
    tti!(SfpMad { a: 6, b: NEG_LN2_HI, c: A, dest: 1, mode: MAD_NONE });
    load_fp32!(2, EXP_FP32_NEG_LN2_LO);
    tti!(SfpMad { a: 6, b: 2, c: 1, dest: 2, mode: MAD_NONE });
    // LReg 1 = r = (((p0 f + p1) f + c2) f + c3) f + c4, each coefficient through LReg 7.
    load_fp32!(7, EXP_FP32_P1);
    // The C++ `r = p0`, a copy the compiler keeps although the SFPMAD after it reads p0 from its own LReg and
    // writes over the copy.
    tti!(SfpMov { src: P0, dest: 1, mode: MOV_ALL_LANES });
    tti!(SfpMad { a: P0, b: 2, c: 7, dest: 1, mode: MAD_NONE });
    load_fp32!(7, EXP_FP32_C2);
    tti!(SfpMad { a: 1, b: 2, c: 7, dest: 1, mode: MAD_NONE });
    load_fp32!(7, EXP_FP32_C3);
    tti!(SfpMad { a: 1, b: 2, c: 7, dest: 1, mode: MAD_NONE });
    load_fp32!(7, EXP_FP32_C4);
    tti!(SfpMad { a: 1, b: 2, c: 7, dest: 1, mode: MAD_NONE });
    // LReg 0 = y = r f + 1 and LReg 1 = r = y f + 1. Between them, LReg 6 = i, the integer the exponent takes: the
    // absolute value of the rounded integer (sfpi's `abs`), with the sign of j as a float (`copysgn`).
    tti!(SfpAbs { imm: 0, src: 0, dest: 7, mode: SFPABS_INT });
    tti!(SfpMad { a: 1, b: 2, c: LREG_ONE, dest: 0, mode: MAD_NONE });
    tti!(SfpSetSgn { imm: 0, src: 7, dest: 6, mode: SETSGN_FROM_DEST });
    tti!(SfpMad { a: 0, b: 2, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    // y = infinity, or NaN from a NaN: the result where the exponent below overflows.
    tti!(SfpMulI { imm: INF_BF16, dest: 0, mode: MAD_NONE });
    // LReg 2 = e = r's exponent as the float holds it, plus i.
    tti!(SfpExExp { imm: 0, src: 1, dest: 2, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 6, dest: 2, mode: IADD_CC_NONE });
    // In the lanes with e < 255 (the sign of e - 255, in LReg 6, sets the flags): y = r with e as its exponent.
    tti!(SAVE_LANES);
    tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 6, mode: IADD_IMM });
    tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
    tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_NONE });
    // Of those, in the lanes with e < 1: y = 0, the underflow.
    tti!(SfpIAdd { imm: MINUS_1, src: 2, dest: 2, mode: IADD_IMM });
    tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    tti!(RESTORE_LANES);
}

/// LReg 5 takes `e^val` of LReg 1 by exp_21f, in the lanes flagged (_sfpu_exp_21f_bf16_ of ckernel_sfpu_exp.h, the
/// way _sfpu_exp_21f_bf16_prgm_ calls it: 1/ln 2 in `LREG_PRGM1`, and c0 to c2 in LReg 4, 3 and 2, where the caller
/// loads them once). With a 16-bit Dst the result is rounded to BF16. LReg 1 keeps `val`; LReg 0 and 6 are used on
/// the way.
///
/// `e^val = 2^(val / ln 2)`. With 127 added, `val / ln 2` as a fixed-point number is the bits of a float whose
/// exponent is the integer part: that float's mantissa, the fraction, is replaced by a polynomial's value for
/// `2^fraction`.
#[inline(always)]
fn exp_21f_bf16(is_fp32_dest_acc_en: bool) {
    const VAL: u32 = 1;
    const C0: u32 = 4;
    const C1: u32 = 3;
    const C2: u32 = 2;
    // LReg 0 = xlog2 = val / ln 2 + 127.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: EXP_21F_BIAS_BF16 });
    tti!(SfpMad { a: VAL, b: LREG_PRGM1, c: 0, dest: 0, mode: MAD_NONE });
    // The upper bound, loaded while SFPMAD's result is on its way.
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: EXP_21F_XLOG2_MAX_BF16 });
    // xlog2 no less than 0, then no more than 255 (SFPSWAP: `b` takes the minimum, `a` the maximum; a constant
    // LReg is not written).
    tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
    tti!(SfpSwap { a: 5, b: 0, mode: SWAP_MIN_MAX });
    // LReg 0 = xlog2 with 23 bits of fraction, as an integer: its mantissa under the hidden bit, shifted left by
    // its exponent (_float_to_int32_for_exp_21f_).
    tti!(SfpExExp { imm: 0, src: 0, dest: 5, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 5, dest: 0, mode: SFPSHFT_NONE });
    // That integer read as a float: LReg 5 = its exponent, the integer part, and LReg 0 = its mantissa, the
    // fraction, converted to a float.
    tti!(SfpExExp { imm: 0, src: 0, dest: 5, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD9 });
    tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
    // LReg 0 = c0 + fraction * (c1 + fraction * c2).
    tti!(SfpMad { a: 0, b: C2, c: C1, dest: 6, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 6, c: C0, dest: 0, mode: MAD_NONE });
    // LReg 5 = the polynomial's value with the integer part as its exponent: 2^integer * 2^fraction.
    tti!(SfpSetExp { imm: 0, src: 0, dest: 5, mode: SETEXP_NONE });
    if !is_fp32_dest_acc_en {
        convert_to_bf16!(5);
    }
}

/// `iterations` vectors to their mish, in form `F` (the loop of calculate_mish).
#[inline(always)]
fn vectors<F: Form>(iterations: u32) {
    F::load_exp_constants();
    for _ in 0..iterations {
        tti!(dst_load(F::X, 0));
        // The lanes with `x < 8`, as `8 > x`; the others keep `x`. The 8 is in LReg 0, which both forms' exponentials
        // write next.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: SAT_HI });
        tti!(SfpGt { imm: 0, src: F::X, dest: 0, mode: SFPCMP_SET_CC });
        F::exp();
        // d = (1 + u)^2 + 1.
        tti!(SfpAdd { a: LREG_ONE, b: F::U, c: LREG_ONE, dest: F::DENOM, mode: MAD_NONE });
        tti!(SfpMad { a: F::DENOM, b: F::DENOM, c: LREG_ONE, dest: F::DENOM, mode: MAD_NONE });
        F::reciprocal();
        // Of those lanes, the ones with `x >= 0`, as `0 <= x`: the result is x * (1 - 2 / d).
        tti!(SAVE_LANES);
        tti!(SfpLe { imm: 0, src: F::X, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: F::FACTOR, format: ImmFormat::Bf16, imm: TWO_BF16 });
        tti!(SfpMad { a: F::INV_DENOM, b: F::FACTOR, c: LREG_ONE, dest: F::FACTOR, mode: MAD_NEGATE_A });
        // The C++ `result = x` from before the compares: the compiler issues it here, for every lane, flagged or not.
        tti!(SfpMov { src: F::X, dest: F::RESULT, mode: MOV_ALL_LANES });
        tti!(SfpMul { a: F::X, b: F::FACTOR, c: LREG_ZERO, dest: F::RESULT, mode: MAD_NONE });
        // And the ones with `x < 0`: the result is x * (u (u + 2) / d). SFPADDI adds in place, so `u + 2` is made in
        // a copy of u.
        tti!(OTHER_LANES);
        tti!(SfpMov { src: F::U, dest: F::FACTOR, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: TWO_BF16, dest: F::FACTOR, mode: MAD_NONE });
        tti!(SfpMul { a: F::U, b: F::FACTOR, c: LREG_ZERO, dest: F::U, mode: MAD_NONE });
        tti!(SfpMul { a: F::U, b: F::INV_DENOM, c: LREG_ZERO, dest: F::U, mode: MAD_NONE });
        tti!(SfpMul { a: F::X, b: F::U, c: LREG_ZERO, dest: F::RESULT, mode: MAD_NONE });
        tti!(RESTORE_LANES);
        tti!(ALL_LANES);
        if !F::IS_FP32_DEST_ACC_EN {
            convert_to_bf16!(F::RESULT);
        }
        tti!(dst_store(F::RESULT, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors to `x * tanh(ln(1 + e^x))` (calculate_mish), in the exact form for the Dst format;
/// `approximation_mode` must be false. Needs `init(false)`: 2.0 in `LREG_PRGM0` and 1/ln 2 in `LREG_PRGM1`. With a
/// 16-bit Dst the result is rounded to BF16, to nearest, before the store truncates it.
///
/// The C++ loop is unrolled by eight, and the compiler shortens the copies with a replay record. Here a vector's
/// instructions are issued for every vector.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    llk_assert!(!approximation_mode);
    if is_fp32_dest_acc_en {
        vectors::<ExactFp32>(iterations);
    } else {
        vectors::<ExactBf16>(iterations);
    }
}
