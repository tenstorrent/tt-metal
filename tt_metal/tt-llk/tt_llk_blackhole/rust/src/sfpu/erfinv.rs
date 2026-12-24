// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// `log_body` below is ckernel_sfpu_log.h's calculate_log_body, and that header says of it:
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

//! The inverse error function of a float tile (ckernel_sfpu_erfinv.h), by Winitzki's approximation ("A handy
//! approximation for the error function and its inverse", 2008). With `l = ln(1 - x*x)` and the paper's constant
//! `a = 0.147`:
//!
//! `erfinv(x) = sign(x) * sqrt(t + sqrt(t*t - l/a))`, where `t = -2/(pi*a) - l/2`.
//!
//! The kernel works on eight vectors, a face: the test runs it per face.
//!
//! Three functions here are other headers' kernels, as this one's calls of them compile, to merge with those
//! headers' ports: `log_init` and `log_body` (ckernel_sfpu_log.h: log_init and calculate_log_body, both for a 16-bit
//! Dst and the natural logarithm), and `sqrt_custom!` (ckernel_sfpu_sqrt_custom.h: sfpu_sqrt_custom).
use super::*;
use crate::llk::kernels::math_common;

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact as BF16: one SFPLOADI of its high half.
macro_rules! load_bf16 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Bf16, imm: $bits >> 16 });
    };
}

/// The FP16 immediate of the FP32 bit pattern `bits`, whose value must be exact as FP16: the sign, the exponent
/// rebased from 127 to 15, and the mantissa's top ten bits.
const fn fp16_imm(bits: u32) -> u32 {
    (bits >> 31) << 15 | (((bits >> 23) & 0xff) + 15 - 127) << 10 | (bits >> 13) & 0x3ff
}

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact in neither BF16 nor FP16: the low half, then the
/// high half.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

const NEG_HALF: u32 = 0xbf00_0000; // -0.5

/// -255, as SFPIADD's 12-bit immediate: a biased exponent less 255 is negative for a finite value, and zero for an
/// infinity or a NaN.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

// The logarithm -------------------------------------------------------------------------------------------------------

/// `ln(2) * 2**-23` (log_init's LOG_TWO * TWO_TO_M23): times `e` as a float, it is `k * ln(2)`.
const LN2_BY_2_POW_23: u32 = 0x33b1_7218; // 8.26295834e-08

/// The coefficients of `log1p(m) = m + m*m * P(m)` for a 16-bit Dst, by the power of m each has in `m*m * P(m)`: the
/// power 4 is loaded where it is used, and 3 and 2 are programmable constants.
const LOG_P4: u32 = 0xbe80_0000; // -0.25
const LOG_P3: u32 = 0x3eba_2000; // 0x1.744p-2
const LOG_P2: u32 = 0xbf00_4000; // -0x1.008p-1

const THREE_QUARTERS: u32 = 0x3f40_0000; // 0.75
const NAN: u32 = 0x7fc0_0000; // a quiet NaN

/// -1, as SFPDIVP2's 12-bit immediate: the exponent one down, so a zero's wraps to 255 and the zero becomes
/// +infinity.
const EXPONENT_DOWN_ONE: u32 = (-1i32 as u32) & 0xfff;

/// The row counters to zero, and the constants `log_body` reads from the programmable LRegs: `ln(2) * 2**-23`, and
/// two coefficients of its polynomial (log_init of ckernel_sfpu_log.h, for a 16-bit Dst).
fn log_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, LN2_BY_2_POW_23);
    // sfpi loads a value exact as FP16 in one SFPLOADI.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: fp16_imm(LOG_P3) });
    tti!(SfpConfig { imm: 0, dest: LREG_PRGM1, mode: CONFIG_FROM_LREG0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: fp16_imm(LOG_P2) });
    tti!(SfpConfig { imm: 0, dest: LREG_PRGM2, mode: CONFIG_FROM_LREG0 });
}

/// LReg 0 takes the natural logarithm of LReg 1 (calculate_log_body of ckernel_sfpu_log.h, with the polynomial for
/// a 16-bit Dst and no change of base). A negative input gives NaN, zero gives -infinity, and +infinity and NaN
/// give themselves. LReg 1 to 6 are used on the way.
///
/// The input `a` is taken as `2**k * t` with t in [0.75, 1.5), so that `ln(a) = k * ln(2) + log1p(m)` with
/// `m = t - 1`. k is carried as `e = k << 23`, the bits it has in a float's exponent field.
#[inline(always)]
fn log_body() {
    // a = 1 * a + 0: -0.0 and subnormals become +0.0.
    tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    // e = the bits of a less the bits of 0.75, mantissa cleared, in LReg 2 (SFPIADD here: `src` less `dest`).
    load_bf16!(2, THREE_QUARTERS);
    tti!(SfpIAdd { imm: 0, src: 1, dest: 2, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetMan { imm: 0, src: 2, dest: 2, mode: SFPSETMAN_IMM });
    // m = the bits of a less e, in LReg 4.
    tti!(SfpMov { src: 2, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: 1, dest: 4, mode: IADD_SUB | IADD_CC_NONE });
    // result = NaN, which the lanes of a negative input keep.
    load_bf16!(0, NAN);
    // m -= 1.
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
    // v_if (a >= 0), as 0 <= a.
    tti!(SfpLe { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // s = m * m, in LReg 6.
    tti!(SfpMul { a: 4, b: 4, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
    // r = (-0.25 * m + P3) * m + P2, in LReg 3, and between its steps e_float = |e| as a float, in LReg 5.
    tti!(SfpAbs { imm: 0, src: 2, dest: 5, mode: SFPABS_INT });
    load_bf16!(3, LOG_P4);
    tti!(SfpMad { a: 3, b: 4, c: LREG_PRGM1, dest: 3, mode: MAD_NONE });
    tti!(SfpCast { src: 5, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMad { a: 3, b: 4, c: LREG_PRGM2, dest: 3, mode: MAD_NONE });
    // a's exponent one down, for the special cases at the end.
    tti!(SfpDivP2 { imm: EXPONENT_DOWN_ONE, src: 1, dest: 1, mode: SFPDIVP2_ADD });
    // r = r * s + m.
    tti!(SfpMad { a: 3, b: 6, c: 4, dest: 3, mode: MAD_NONE });
    // e_float takes e's sign, in e's LReg.
    tti!(SfpSetSgn { imm: 0, src: 5, dest: 2, mode: SETSGN_FROM_DEST });
    // result = e_float * ln(2) * 2**-23 + r.
    tti!(SfpMad { a: 2, b: LREG_PRGM0, c: 3, dest: 0, mode: MAD_NONE });
    // Where a is not finite (the input was zero, infinity or NaN), result *= a: -infinity for zero. This compare
    // ends the block of the one above, so the compiler does not save the lane flags for it.
    tti!(SfpExExp { imm: 0, src: 1, dest: 2, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 2, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
}

// The square root -----------------------------------------------------------------------------------------------------

/// The fast inverse square root's seed constant (the high half of 0x5f37_0000), and the 1.5 of its Newton-Raphson
/// step.
const INVERSE_SQRT_MAGIC: u32 = 0x5f37_0000;
const ONE_AND_HALF: u32 = 0x3fc0_0000; // 1.5

/// A shift right by one bit, as SFPSHFT's 12-bit immediate.
const RIGHT_1: u32 = (-1i32 as u32) & 0xfff;

/// LReg 0 to its square root (sfpu_sqrt_custom of ckernel_sfpu_sqrt_custom.h, with two Newton-Raphson steps and no
/// test for the negative infinity): where the value is finite and not zero, an estimate y of `1 / sqrt(v)`, from
/// the magic constant less half the value's bits, is improved twice by `y = y * (1.5 - v/2 * y*y)`, and the result
/// is `y * v`. Elsewhere the value stays: both zeros and +infinity are their own square roots.
///
/// LReg 1 is used on the way, and so are the three the call names: `$approx` for the estimate, `$neg_half` for
/// `-v/2` and `$c` for the 1.5. They differ between the kernel's two calls, as the compiler has other values to keep.
macro_rules! sqrt_custom {
    ($approx:expr, $neg_half:expr, $c:expr) => {
        // v_if (v != 0 && is_finite(v)): the second test narrows the first's lanes to those where the biased
        // exponent less 255 is negative.
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
        tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: MINUS_255, src: 1, dest: 1, mode: IADD_IMM });
        // approx = magic - (the bits of v >> 1), an integer subtraction (SFPIADD here: `src` less `dest`).
        load_bf16!(1, INVERSE_SQRT_MAGIC);
        tti!(SfpShft { imm: RIGHT_1, src: 0, dest: $approx, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
        tti!(SfpIAdd { imm: 0, src: 1, dest: $approx, mode: IADD_SUB | IADD_CC_NONE });
        // neg_half_val = v * -0.5, in a copy.
        tti!(SfpMov { src: 0, dest: $neg_half, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: NEG_HALF >> 16, dest: $neg_half, mode: MAD_NONE });
        // approx = ((approx * approx) * neg_half_val + 1.5) * approx, into LReg 1. The 1.5 is loaded at each use.
        tti!(SfpMul { a: $approx, b: $approx, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        load_bf16!($c, ONE_AND_HALF);
        tti!(SfpMad { a: 1, b: $neg_half, c: $c, dest: 1, mode: MAD_NONE });
        tti!(SfpMul { a: 1, b: $approx, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        // The same again, by way of the first estimate's LReg.
        tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: $approx, mode: MAD_NONE });
        load_bf16!($c, ONE_AND_HALF);
        tti!(SfpMad { a: $approx, b: $neg_half, c: $c, dest: $approx, mode: MAD_NONE });
        tti!(SfpMul { a: $approx, b: 1, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        // out = approx * v.
        tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

// The inverse error function ------------------------------------------------------------------------------------------

/// The two constants the paper's `a = 0.147` gives (TwoPiA, OneDivA).
const NEG_TWO_BY_PI_A: u32 = 0xc08a_957a; // -2 / (pi * a) = -4.330746750799873
const ONE_BY_A: u32 = 0x40d9_afe4; // 1 / a = 6.802721088435375

/// The row counters to zero, and the logarithm's init (erfinv_init), which zeroes them again. Follows the frame's
/// `init`.
pub fn init() {
    math_common::reset_counters();
    log_init();
}

/// Eight vectors to their inverse error function (calculate_erfinv, around calculate_erfinv_body). The C++ kernel
/// takes an approximation mode and does not read it. Its loop is unrolled, and the compiler shortens the copies with
/// a replay record.
pub fn calculate() {
    const ITERATIONS: u32 = 8;
    for _ in 0..ITERATIONS {
        tti!(dst_load(1, 0));
        // log_value = ln(1 - x*x), in LReg 0. The argument is -(x * x) + 1.
        tti!(SfpMad { a: 1, b: 1, c: LREG_ONE, dest: 1, mode: MAD_NEGATE_A });
        log_body();
        // tmp = -2/(pi*a) + -0.5 * log_value, in LReg 2.
        load_bf16!(2, NEG_HALF);
        load_fp32!(1, NEG_TWO_BY_PI_A);
        tti!(SfpMad { a: 0, b: 2, c: 1, dest: 2, mode: MAD_NONE });
        // calculated_value = tmp * tmp - log_value * (1/a): the product negated, then tmp * tmp added to it.
        load_fp32!(1, ONE_BY_A);
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 2, b: 2, c: 0, dest: 0, mode: MAD_NONE });
        // intermediate_result = sqrt(calculated_value). tmp is in LReg 2, so the square root works in 3, 4 and 5.
        sqrt_custom!(3, 4, 5);
        // calculated_value = tmp + intermediate_result, as 1 * tmp + it.
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: 0, dest: 0, mode: MAD_NONE });
        // result = sqrt(calculated_value).
        sqrt_custom!(2, 3, 4);
        // The vector again, for its sign: no LReg was left to keep it in. It takes the result's magnitude.
        tti!(dst_load(1, 0));
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_FROM_DEST });
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}
