// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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

//! Natural logarithm of a float tile, and its logarithm to base two (ckernel_sfpu_log.h: log_init and
//! calculate_log; the header's _calculate_log_ family is not here).
//!
//! The input `a` is taken as `2^k * t` with `t` in [0.75, 1.5), so that `ln(a) = k * ln(2) + log1p(m)` with
//! `m = t - 1`. `k` is carried as `e = k << 23`, the bits it has in a float's exponent field: `e` is the bits of `a`
//! less the bits of 0.75, mantissa cleared, and `t` is the bits of `a` less `e`. `log1p(m)` is `m + m^2 * P(m)`, with
//! a `P` of degree 8 for a 32-bit Dst and of degree 2 for a 16-bit one. A negative input gives NaN, zero gives
//! -infinity, and +infinity and NaN give themselves.
use super::*;
use crate::llk::helpers::hw::assert_failed;
use crate::llk::kernels::math_common;

/// `ln(2) * 2^-23` (log_init's LOG_TWO * TWO_TO_M23): times `e` as a float, it is `k * ln(2)`.
const LN2_BY_2_POW_23: u32 = 0x33b1_7218;

// P's coefficients for a 32-bit Dst, by the power of m each has in `m^2 * P(m)`. The powers 10 to 5 are exact as
// FP16 and loaded where they are used, 4 and 3 are programmable constants, and 2 is -0.5.
pub(super) const FP32_P10_FP16: u32 = 0xaa4b; // -0x1.92cp-5
pub(super) const FP32_P9_FP16: u32 = 0x2ee1; // 0x1.b84p-4
pub(super) const FP32_P8_FP16: u32 = 0xb031; // -0x1.0c4p-3
pub(super) const FP32_P7_FP16: u32 = 0x309d; // 0x1.274p-3
pub(super) const FP32_P6_FP16: u32 = 0xb154; // -0x1.55p-3
pub(super) const FP32_P5_FP16: u32 = 0x3266; // 0x1.998p-3
const FP32_P4: u32 = 0xbe80_000d; // -0x1.00001ap-2
const FP32_P3: u32 = 0x3eaa_aab9; // 0x1.555572p-2

// P's coefficients for a 16-bit Dst: the power 4 is -0.25, and 3 and 2 are programmable constants, both exact as
// FP16.
const BF16_P3_FP16: u32 = 0x35d1; // 0x1.744p-2
const BF16_P2_FP16: u32 = 0xb802; // -0x1.008p-1

// Values exact as BF16, each the 16 bits of the SFPLOADI that loads it.
pub(super) const THREE_QUARTERS_BF16: u32 = 0x3f40; // 0.75
pub(super) const NEG_QUARTER_BF16: u32 = 0xbe80; // -0.25
pub(super) const NEG_HALF_BF16: u32 = 0xbf00; // -0.5
pub(super) const NAN_BF16: u32 = 0x7fc0; // a quiet NaN
const TWO_POW_M23_BF16: u32 = 0x3400; // 2^-23
/// Not a float: 0xc0c0_0000 is the two's complement of the bits of 0.75 (0x3f40_0000), for an integer add in place
/// of a subtract.
const NEG_BITS_OF_THREE_QUARTERS_BF16: u32 = 0xc0c0;

/// -1 as SFPDIVP2's immediate: the exponent one down, so a zero's wraps to 255 and the zero becomes +infinity.
const EXPONENT_DOWN_ONE: u32 = (-1i32 as u32) & 0xfff;
/// -255 as SFPIADD's 12-bit immediate: a biased exponent less 255 is not negative only for an infinity or a NaN.
const NEG_255: u32 = (-255i32 as u32) & 0xfff;

/// The row counter four vectors on (log_advance_dst's step).
const NEXT_FOUR_VECTORS: IncRwc = IncRwc { cr: 0, d: 8, b: 0, a: 0 };

/// The row counters to zero, and the constants `calculate` reads from the programmable LRegs (log_init):
/// `ln(2) * 2^-23`, and two coefficients of the polynomial that fits the Dst format. Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, LN2_BY_2_POW_23);
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM1, FP32_P4);
        set_prgm_float(LREG_PRGM2, FP32_P3);
    } else {
        // sfpi loads a value exact as FP16 in one SFPLOADI.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: BF16_P3_FP16 });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM1, mode: CONFIG_FROM_LREG0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: BF16_P2_FP16 });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM2, mode: CONFIG_FROM_LREG0 });
    }
}

/// A Horner step of the polynomial for a 32-bit Dst, `r = r * m + coefficient`: the coefficient, exact as FP16,
/// goes through LReg `$c`.
macro_rules! horner_fp16 {
    ($r:expr, $m:expr, $c:expr, $coefficient:expr) => {
        tti!(SfpLoadI { lreg: $c, format: ImmFormat::Fp16, imm: $coefficient });
        tti!(SfpMad { a: $r, b: $m, c: $c, dest: $r, mode: MAD_NONE });
    };
}
pub(super) use horner_fp16;

/// Vector `d` past the row counter to its natural logarithm, for a 16-bit Dst (log_bf16_row: calculate_log_body as
/// compiled, scheduled by hand). LReg 6 holds -0.25 and LReg 7 the negated bits of 0.75; `calculate` loads them.
/// The C++ kernel records the sixteen instructions after the load in the replay buffer for vector 0, and plays them
/// for the others.
fn bf16_row(d: u32) {
    push(dst_load(0, d));
    // a = in * 1 + 0, in LReg 1: -0.0 and subnormals become +0.0.
    tti!(SfpMad { a: 0, b: LREG_ONE, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    // result = NaN, which the lanes of a negative input keep.
    tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: NAN_BF16 });
    // LReg 2 = a with its exponent one down, for the special cases at the end.
    tti!(SfpDivP2 { imm: EXPONENT_DOWN_ONE, src: 1, dest: 2, mode: SFPDIVP2_ADD });
    // e = the bits of a less the bits of 0.75, mantissa cleared, in LReg 3; LReg 5 = e as sign-magnitude.
    tti!(SfpIAdd { imm: 0, src: 7, dest: 1, mode: IADD_CC_NONE });
    tti!(SfpSetMan { imm: 0, src: 1, dest: 3, mode: SFPSETMAN_IMM });
    tti!(SfpCast { src: 3, dest: 5, mode: SFPCAST_INT32_SM32 });
    // m = (the bits of the input less e) - 1, in LReg 3.
    tti!(SfpIAdd { imm: 0, src: 0, dest: 3, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpMad { a: 3, b: LREG_ONE, c: LREG_NEG_ONE, dest: 3, mode: MAD_NONE });
    // v_if (a >= 0): the exponent step kept a's sign.
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_GTE0 });
    // r = (-0.25 * m + P3) * m + P2, in LReg 1; s = m * m, in LReg 0.
    tti!(SfpMad { a: 6, b: 3, c: LREG_PRGM1, dest: 1, mode: MAD_NONE });
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 3, c: LREG_PRGM2, dest: 1, mode: MAD_NONE });
    // e_float = e as a float, sign included.
    tti!(SfpCast { src: 5, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
    // r = r * s + m.
    tti!(SfpMad { a: 1, b: 0, c: 3, dest: 1, mode: MAD_NONE });
    // LReg 3 = the biased exponent of LReg 2, for the test below.
    tti!(SfpExExp { imm: 0, src: 2, dest: 3, mode: SFPEXEXP_NODEBIAS });
    // result = e_float * ln(2) * 2^-23 + r.
    tti!(SfpMad { a: 5, b: LREG_PRGM0, c: 1, dest: 4, mode: MAD_NONE });
    // Where LReg 2 is not finite (the input was zero, infinity or NaN), result *= LReg 2: -infinity for zero.
    tti!(SfpIAdd { imm: NEG_255, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMul { a: 4, b: 2, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    tti!(ALL_LANES);
    // To BF16, round to nearest; `b` is not read.
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 4, dest: 4, mode: STOCH_FP32_TO_BF16 });
    push(dst_store(4, d));
}

/// Vector `d` past the row counter to its natural logarithm, for a 32-bit Dst (log_fp32_row: calculate_log_body as
/// compiled, scheduled by hand). LReg 6 holds P9 and LReg 7 holds -0.5; `calculate` loads them. The C++ kernel
/// records the sixteen instructions after the load in the replay buffer for vector 0, and plays them for the others.
fn fp32_row(d: u32) {
    push(dst_load(0, d));
    // a = in * 1 + 0, in LReg 0: -0.0 and subnormals become +0.0.
    tti!(SfpMad { a: 0, b: LREG_ONE, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    // e = the bits of a less the bits of 0.75, mantissa cleared, in LReg 2; LReg 3 = e as sign-magnitude.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
    tti!(SfpIAdd { imm: 0, src: 0, dest: 1, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetMan { imm: 0, src: 1, dest: 2, mode: SFPSETMAN_IMM });
    tti!(SfpCast { src: 2, dest: 3, mode: SFPCAST_INT32_SM32 });
    // m = (the bits of a less e) - 1, in LReg 2; between the two, e_float = e as a float, sign included.
    tti!(SfpIAdd { imm: 0, src: 0, dest: 2, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpCast { src: 3, dest: 3, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMad { a: 2, b: LREG_ONE, c: LREG_NEG_ONE, dest: 2, mode: MAD_NONE });
    // r = P10, then Horner steps down to P5, in LReg 4; the first coefficient is the one held in LReg 6.
    tti!(SfpLoadI { lreg: 4, format: ImmFormat::Fp16, imm: FP32_P10_FP16 });
    tti!(SfpMad { a: 4, b: 2, c: 6, dest: 4, mode: MAD_NONE });
    horner_fp16!(4, 2, 5, FP32_P8_FP16);
    horner_fp16!(4, 2, 5, FP32_P7_FP16);
    horner_fp16!(4, 2, 5, FP32_P6_FP16);
    horner_fp16!(4, 2, 5, FP32_P5_FP16);
    // s = m * m, in LReg 1.
    tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    // r = r * m + P4.
    tti!(SfpMad { a: 4, b: 2, c: LREG_PRGM1, dest: 4, mode: MAD_NONE });
    // result = NaN, which the lanes of a negative input keep.
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: NAN_BF16 });
    // r = r * m + P3.
    tti!(SfpMad { a: 4, b: 2, c: LREG_PRGM2, dest: 4, mode: MAD_NONE });
    // a's exponent one down, for the special cases at the end.
    tti!(SfpDivP2 { imm: EXPONENT_DOWN_ONE, src: 0, dest: 0, mode: SFPDIVP2_ADD });
    // r = r * m - 0.5.
    tti!(SfpMad { a: 4, b: 2, c: 7, dest: 4, mode: MAD_NONE });
    // v_if (a >= 0): the exponent step kept a's sign.
    tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_GTE0 });
    // r = r * s + m.
    tti!(SfpMad { a: 4, b: 1, c: 2, dest: 4, mode: MAD_NONE });
    // LReg 2 = a's biased exponent, for the test below.
    tti!(SfpExExp { imm: 0, src: 0, dest: 2, mode: SFPEXEXP_NODEBIAS });
    // result = e_float * ln(2) * 2^-23 + r.
    tti!(SfpMad { a: 3, b: LREG_PRGM0, c: 4, dest: 5, mode: MAD_NONE });
    // Where a is not finite (the input was zero, infinity or NaN), result *= a: -infinity for zero.
    tti!(SfpIAdd { imm: NEG_255, src: 2, dest: 2, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMul { a: 5, b: 0, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(ALL_LANES);
    push(dst_store(5, d));
}

/// A form calculate_log_body compiles to on its exact base-two path: the polynomial, and the LRegs sfpi keeps the
/// body's values in, which differ between the two. In both, LReg 5 holds `|e|` and then `e_float`, and LReg 6
/// holds `s`.
struct Form {
    /// The polynomial for a 32-bit Dst, and no rounding of the result to BF16.
    fp32: bool,
    /// `a`.
    a: u32,
    /// `e`, then `e_float` with `e`'s sign.
    e: u32,
    /// `m`, then the scale factor.
    m: u32,
    /// `r`.
    r: u32,
    /// `result`.
    result: u32,
    /// `a`'s biased exponent, for the test for a value that is not finite.
    exponent: u32,
}

const FP32_FORM: Form = Form { fp32: true, a: 2, e: 3, m: 1, r: 0, result: 4, exponent: 0 };
const BF16_FORM: Form = Form { fp32: false, a: 0, e: 1, m: 4, r: 3, result: 2, exponent: 1 };

/// The vector at the row counter to its logarithm to base two, in form `$f` (calculate_log's loop body around
/// calculate_log_body with HAS_BASE_SCALING and IS_BASE_TWO). `$scale` is 1/ln(2) as FP32 bits, a run-time value
/// that does not fit 16 bits: sfpi loads it as an integer, the low half and then the high half.
macro_rules! log_base_two_vector {
    ($f:expr, $scale:expr) => {
        tti!(dst_load($f.a, 0));
        // a = 1 * a + 0: -0.0 and subnormals become +0.0.
        tti!(SfpAdd { a: LREG_ONE, b: $f.a, c: LREG_ZERO, dest: $f.a, mode: MAD_NONE });
        // e = the bits of a less the bits of 0.75, mantissa cleared.
        tti!(SfpLoadI { lreg: $f.e, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
        tti!(SfpIAdd { imm: 0, src: $f.a, dest: $f.e, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetMan { imm: 0, src: $f.e, dest: $f.e, mode: SFPSETMAN_IMM });
        // m = the bits of a less e.
        tti!(SfpMov { src: $f.e, dest: $f.m, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: $f.a, dest: $f.m, mode: IADD_SUB | IADD_CC_NONE });
        // result = NaN, which the lanes of a negative input keep.
        tti!(SfpLoadI { lreg: $f.result, format: ImmFormat::Bf16, imm: NAN_BF16 });
        // m -= 1.
        tti!(SfpAdd { a: LREG_ONE, b: $f.m, c: LREG_NEG_ONE, dest: $f.m, mode: MAD_NONE });
        // v_if (a >= 0), as 0 <= a.
        tti!(SfpLe { imm: 0, src: $f.a, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // s = m * m.
        tti!(SfpMul { a: $f.m, b: $f.m, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
        // r = P(m), and between its steps e_float = |e| as a float.
        if $f.fp32 {
            tti!(SfpLoadI { lreg: $f.r, format: ImmFormat::Fp16, imm: FP32_P10_FP16 });
            horner_fp16!($f.r, $f.m, 5, FP32_P9_FP16);
            horner_fp16!($f.r, $f.m, 5, FP32_P8_FP16);
            horner_fp16!($f.r, $f.m, 5, FP32_P7_FP16);
            horner_fp16!($f.r, $f.m, 5, FP32_P6_FP16);
            horner_fp16!($f.r, $f.m, 5, FP32_P5_FP16);
            tti!(SfpAbs { imm: 0, src: $f.e, dest: 5, mode: SFPABS_INT });
            tti!(SfpMad { a: $f.r, b: $f.m, c: LREG_PRGM1, dest: $f.r, mode: MAD_NONE });
            tti!(SfpCast { src: 5, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
            tti!(SfpMad { a: $f.r, b: $f.m, c: LREG_PRGM2, dest: $f.r, mode: MAD_NONE });
            tti!(SfpLoadI { lreg: 7, format: ImmFormat::Bf16, imm: NEG_HALF_BF16 });
            tti!(SfpMad { a: $f.r, b: $f.m, c: 7, dest: $f.r, mode: MAD_NONE });
        } else {
            tti!(SfpAbs { imm: 0, src: $f.e, dest: 5, mode: SFPABS_INT });
            tti!(SfpLoadI { lreg: $f.r, format: ImmFormat::Bf16, imm: NEG_QUARTER_BF16 });
            tti!(SfpMad { a: $f.r, b: $f.m, c: LREG_PRGM1, dest: $f.r, mode: MAD_NONE });
            tti!(SfpCast { src: 5, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
            tti!(SfpMad { a: $f.r, b: $f.m, c: LREG_PRGM2, dest: $f.r, mode: MAD_NONE });
        }
        // a's exponent one down, for the special cases at the end.
        tti!(SfpDivP2 { imm: EXPONENT_DOWN_ONE, src: $f.a, dest: $f.a, mode: SFPDIVP2_ADD });
        // r = r * s + m.
        tti!(SfpMad { a: $f.r, b: 6, c: $f.m, dest: $f.r, mode: MAD_NONE });
        // e_float takes e's sign, in e's LReg.
        tti!(SfpSetSgn { imm: 0, src: 5, dest: $f.e, mode: SETSGN_FROM_DEST });
        // result = e_float * 2^-23 + r * scale: the exponent's term stays exact. The scale takes m's LReg.
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: TWO_POW_M23_BF16 });
        push(SfpLoadI { lreg: $f.m, format: ImmFormat::UInt16, imm: $scale & 0xffff });
        push(SfpLoadI { lreg: $f.m, format: ImmFormat::High16, imm: $scale >> 16 });
        tti!(SfpMul { a: $f.r, b: $f.m, c: LREG_ZERO, dest: $f.r, mode: MAD_NONE });
        tti!(SfpMad { a: $f.e, b: 5, c: $f.r, dest: $f.result, mode: MAD_NONE });
        // Where a is not finite (the input was zero, infinity or NaN), result *= a: -infinity for zero.
        tti!(SfpExExp { imm: 0, src: $f.a, dest: $f.exponent, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: NEG_255, src: $f.exponent, dest: $f.exponent, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpMul { a: $f.result, b: $f.a, c: LREG_ZERO, dest: $f.result, mode: MAD_NONE });
        tti!(ALL_LANES);
        if !$f.fp32 {
            // To BF16, round to nearest; `b` is not read.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: $f.result,
                dest: $f.result,
                mode: STOCH_FP32_TO_BF16
            });
        }
        tti!(dst_store($f.result, 0));
    };
}

/// `iterations` vectors to their natural logarithm, or with `has_base_scaling` and `is_base_two` to their logarithm
/// to base two, for which `log_base_scale_factor` must be 1/ln(2) as FP32 bits (calculate_log; its
/// APPROXIMATION_MODE and FAST_APPROX select nothing).
///
/// The natural logarithm of a multiple of four vectors is the C++ kernel's hand-scheduled form: the vectors are
/// addressed from the row counter, which moves past them at the end. Anything else is the compiled loop over
/// calculate_log_body. Of that loop's forms only the base-two one is here: a natural logarithm of another number of
/// vectors and a scale to another base have no launch to be checked against, and stop the kernel.
pub fn calculate(
    iterations: u32,
    has_base_scaling: bool,
    is_fp32_dest_acc_en: bool,
    is_base_two: bool,
    log_base_scale_factor: u32,
) {
    if !has_base_scaling && iterations % 4 == 0 {
        if is_fp32_dest_acc_en {
            tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: FP32_P9_FP16 });
            tti!(SfpLoadI { lreg: 7, format: ImmFormat::Bf16, imm: NEG_HALF_BF16 });
            for d in 0..iterations {
                fp32_row(d);
            }
        } else {
            tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: NEG_QUARTER_BF16 });
            tti!(SfpLoadI { lreg: 7, format: ImmFormat::Bf16, imm: NEG_BITS_OF_THREE_QUARTERS_BF16 });
            for d in 0..iterations {
                bf16_row(d);
            }
        }
        // log_advance_dst.
        for _ in 0..iterations / 4 {
            tti!(NEXT_FOUR_VECTORS);
        }
        return;
    }
    if !(has_base_scaling && is_base_two) {
        assert_failed();
    }
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            log_base_two_vector!(FP32_FORM, log_base_scale_factor);
        } else {
            log_base_two_vector!(BF16_FORM, log_base_scale_factor);
        }
        tti!(NEXT_VECTOR);
    }
}
