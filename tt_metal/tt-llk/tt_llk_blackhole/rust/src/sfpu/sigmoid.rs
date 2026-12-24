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

//! Sigmoid of a float tile, `1 / (1 + exp(-x))` (ckernel_sfpu_sigmoid.h); in approximation mode, the lookup of
//! sigmoid_appx.rs.
//!
//! The exact form is built from an exponential (ckernel_sfpu_exp.h) and a reciprocal (ckernel_sfpu_recip.h). The
//! pieces of those two headers it uses are here, with their constants, as macros that take the LRegs of their
//! values: `exp_fp32_accurate!`, `exp_21f_bf16_of_negated!`, `reciprocal_iter_2!` and `reciprocal_iter_1!`.
//!
//! Which LReg holds which value is the compiler's choice, and the choice depends on how many vectors a call covers.
//! The C++ loop over the vectors is unrolled by eight. Over more than eight vectors a loop remains, and every vector
//! goes through the same LRegs. Over eight (a face) no loop remains, and in the last vector the compiler reuses the
//! LRegs of the constants loaded before the first, each after its last read. So a vector's instructions are written
//! once, over a table of LRegs, and the tables are the compiler's allocations.
use super::*;
use crate::llk::kernels::math_common;

/// The vectors the C++ loop is unrolled by (`#pragma GCC unroll 8`): a call over no more than these is straight-line
/// code.
pub(super) const UNROLL: u32 = 8;

/// 1/ln 2 (EXP_21F_ONE_LN2, EXP_FP32_LOG2E), which both exponentials read from programmable constant 1, and the 2
/// the reciprocal's Newton steps read from programmable constant 0.
const ONE_LN2: u32 = 0x3fb8_aa3b; // 1.44269502
const TWO: u32 = 0x4000_0000; // 2.0

/// The polynomial of _sfpu_exp_21f_bf16_ for 2 to the power of a fraction, the fraction as a 23-bit integer
/// (EXP_21F_C0 to C2).
pub(super) const EXP_21F_C0: u32 = 0x3f80_3885; // 1.0017248
const EXP_21F_C1: u32 = 0x33a8_5ada; // 7.839635491371155e-08
const EXP_21F_C2: u32 = 0x27ac_a418; // 4.791750143340323e-15

/// The constants of _sfpu_exp_fp32_accurate_: -ln 2 in two parts, and the polynomial's coefficients from the
/// highest power down (EXP_FP32_NEG_LN2_HI and LO, EXP_FP32_P0 and P1, EXP_FP32_C2 to C4).
pub(super) const EXP_FP32_NEG_LN2_HI: u32 = 0xbf31_7200; // -6.93145752e-1
pub(super) const EXP_FP32_NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6
pub(super) const EXP_FP32_P0_FP16: u32 = 0x15a5; // 1.37805939e-3, which is exact as FP16
pub(super) const EXP_FP32_P1: u32 = 0x3c09_2f6e; // 8.37312452e-3
pub(super) const EXP_FP32_C2: u32 = 0x3d2a_adad; // 4.16695364e-2
pub(super) const EXP_FP32_C3: u32 = 0x3e2a_aa28; // 1.66664720e-1
pub(super) const EXP_FP32_C4: u32 = 0x3eff_fffb; // 4.99999851e-1

/// BF16 immediates.
const BF16_127: u32 = 0x42fe; // 127.0
const BF16_255: u32 = 0x437f; // 255.0
const BF16_INFINITY: u32 = 0x7f80;
const BF16_NEG_ZERO: u32 = 0x8000; // -0.0

/// SFPIADD's 12-bit immediate for the two exponent tests of _sfpu_exp_fp32_accurate_.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;

/// The row counters to zero; then for the exact form the two programmable constants it reads, 2 (sfpu_reciprocal_init)
/// and 1/ln 2 (_init_exp_hoisted_prgm_consts_), and for the approximation the lookup's segments (sigmoid_init).
/// Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    if approximation_mode {
        sigmoid_appx::init();
    } else {
        set_prgm_float(LREG_PRGM0, TWO);
        set_prgm_float(LREG_PRGM1, ONE_LN2);
    }
}

/// `iterations` vectors to their sigmoid (calculate_sigmoid). The exact form computes `exp(-x)` to FP32 accuracy
/// and takes two Newton steps on the reciprocal when Dst is 32-bit; otherwise it computes it to about 21 bits, takes
/// one step, and rounds the result to BF16.
pub fn calculate(approximation_mode: bool, is_fp32_dest_acc_en: bool, iterations: u32) {
    if approximation_mode {
        sigmoid_appx::calculate(iterations);
    } else if is_fp32_dest_acc_en {
        calculate_fp32(iterations);
    } else {
        calculate_bf16(iterations);
    }
}

// From ckernel_sfpu_exp.h ---------------------------------------------------------------------------------------------

/// `exp($a)` to FP32 accuracy, into `$y` (_sfpu_exp_fp32_accurate_ with `unsafe` and `base_two` false, 1/ln 2 in
/// programmable constant 1, and -ln 2's high part and the polynomial's first two coefficients in LRegs the caller
/// loaded): `a = j ln 2 + f` with `j` an integer, a polynomial for `exp(f)`, and `j` added to its exponent. The result
/// is infinity where that exponent passes the format's top and zero where it is below the normal floats'. `$a` is
/// not kept; the other LRegs named are used on the way.
macro_rules! exp_fp32_accurate {
    (a: $a:expr, neg_ln2_hi: $neg_ln2_hi:expr, p0: $p0:expr, p1: $p1:expr, j: $j:expr, jf: $jf:expr, f0: $f0:expr,
     lo: $lo:expr, f: $f:expr, k: $k:expr, y: $y:expr) => {
        // j = a / ln 2, rounded to an integer in place (sign-magnitude), and that integer as a float.
        tti!(SfpMul { a: LREG_PRGM1, b: $a, c: LREG_ZERO, dest: $j, mode: MAD_NONE });
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $j,
            dest: $j,
            mode: STOCH_FP32_TO_SMAG16
        });
        tti!(SfpCast { src: $j, dest: $jf, mode: SFPCAST_SM32_TO_FP32_RNE });
        // f = a - j ln 2, ln 2 in two parts.
        tti!(SfpMad { a: $jf, b: $neg_ln2_hi, c: $a, dest: $f0, mode: MAD_NONE });
        tti!(load_low($lo, EXP_FP32_NEG_LN2_LO));
        tti!(load_high($lo, EXP_FP32_NEG_LN2_LO));
        tti!(SfpMad { a: $jf, b: $lo, c: $f0, dest: $f, mode: MAD_NONE });
        // exp(f) by Horner's rule, the first coefficient read where the caller loaded it.
        tti!(SfpMad { a: $p0, b: $f, c: $p1, dest: $y, mode: MAD_NONE });
        tti!(load_low($k, EXP_FP32_C2));
        tti!(load_high($k, EXP_FP32_C2));
        tti!(SfpMad { a: $y, b: $f, c: $k, dest: $y, mode: MAD_NONE });
        tti!(load_low($k, EXP_FP32_C3));
        tti!(load_high($k, EXP_FP32_C3));
        tti!(SfpMad { a: $y, b: $f, c: $k, dest: $y, mode: MAD_NONE });
        tti!(load_low($k, EXP_FP32_C4));
        tti!(load_high($k, EXP_FP32_C4));
        tti!(SfpMad { a: $y, b: $f, c: $k, dest: $y, mode: MAD_NONE });
        // Between the last two steps, j from sign-magnitude to two's complement: SFPABS negates a negative one, and
        // the sign of the float over that makes it the integer.
        tti!(SfpAbs { imm: 0, src: $j, dest: $j, mode: SFPABS_INT });
        tti!(SfpMad { a: $y, b: $f, c: LREG_ONE, dest: $y, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: $j, dest: $jf, mode: SETSGN_FROM_DEST });
        // The polynomial's value goes to f's LReg. y keeps the step before it and is multiplied by infinity: the
        // result on overflow, infinity or NaN.
        tti!(SfpMad { a: $y, b: $f, c: LREG_ONE, dest: $f, mode: MAD_NONE });
        tti!(SfpMulI { imm: BF16_INFINITY, dest: $y, mode: MAD_NONE });
        // e = the polynomial's exponent field + j.
        tti!(SfpExExp { imm: 0, src: $f, dest: $j, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: 0, src: $jf, dest: $j, mode: IADD_CC_NONE });
        // Where e < 255 (the lanes where e - 255, which goes to a free LReg, is negative): y = the polynomial's
        // value with e as its exponent. SFPSETEXP reads the exponent from its destination, so e is copied there.
        tti!(SfpIAdd { imm: MINUS_255, src: $j, dest: $jf, mode: IADD_IMM });
        tti!(SfpMov { src: $j, dest: $y, mode: MOV_NONE });
        tti!(SfpSetExp { imm: 0, src: $f, dest: $y, mode: SETEXP_NONE });
        // Of those lanes, where e < 1 (e - 1 in place: e is not read again): y = 0.
        tti!(SfpIAdd { imm: MINUS_1, src: $j, dest: $j, mode: IADD_IMM });
        tti!(SfpMov { src: LREG_ZERO, dest: $y, mode: MOV_NONE });
        tti!(ALL_LANES);
    };
}

/// `exp(-$val)` to about 21 bits, into `$k` (_sfpu_exp_21f_bf16_ with `is_fp32_dest_acc_en` true, which leaves the
/// result unrounded, 1/ln 2 in programmable constant 1 and the polynomial's coefficients in LRegs the caller
/// loaded; the argument is the caller's `-val`, a negation the compiler folds into the first SFPMAD). `$val` is not
/// kept, and `$p` is used on the way.
macro_rules! exp_21f_bf16_of_negated {
    (val: $val:expr, k: $k:expr, p: $p:expr, c0: $c0:expr, c1: $c1:expr, c2: $c2:expr) => {
        // xlog2 = -val / ln 2 + 127, clamped to [0, 255]. SFPSWAP: `b` takes the minimum and `a` the maximum; a
        // constant LReg is not written.
        tti!(SfpLoadI { lreg: $k, format: ImmFormat::Bf16, imm: BF16_127 });
        tti!(SfpMad { a: $val, b: LREG_PRGM1, c: $k, dest: $val, mode: MAD_NEGATE_A });
        tti!(SfpLoadI { lreg: $k, format: ImmFormat::Bf16, imm: BF16_255 });
        tti!(SfpSwap { a: $val, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: $k, b: $val, mode: SWAP_MIN_MAX });
        // xlog2 as an integer with 23 fraction bits (_float_to_int32_for_exp_21f_): its mantissa under the hidden
        // bit, shifted left by its exponent.
        tti!(SfpExExp { imm: 0, src: $val, dest: $k, mode: SFPEXEXP_DEBIAS });
        tti!(SfpExMan { imm: 0, src: $val, dest: $val, mode: SFPEXMAN_PAD8 });
        tti!(SfpShft { imm: 0, src: $k, dest: $val, mode: SFPSHFT_BY_LREG });
        // That integer's bits, read as a float, have xlog2's integer part as the exponent field and its fraction as
        // the mantissa. The fraction goes on as a float.
        tti!(SfpExExp { imm: 0, src: $val, dest: $k, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpExMan { imm: 0, src: $val, dest: $val, mode: SFPEXMAN_PAD9 });
        tti!(SfpCast { src: $val, dest: $val, mode: SFPCAST_SM32_TO_FP32_RNE });
        // 2 to the fraction by the polynomial, then the integer part as its exponent: SFPSETEXP reads the exponent
        // from its destination, which is where the result is left.
        tti!(SfpMad { a: $val, b: $c2, c: $c1, dest: $p, mode: MAD_NONE });
        tti!(SfpMad { a: $val, b: $p, c: $c0, dest: $val, mode: MAD_NONE });
        tti!(SfpSetExp { imm: 0, src: $val, dest: $k, mode: SETEXP_NONE });
    };
}

// From ckernel_sfpu_recip.h -------------------------------------------------------------------------------------------

/// `1 / $x` into `$y` (sfpu_reciprocal_iter with `max_iter` 2): SFPARECIP's estimate, then two Newton steps
/// `y = y * (2 - x * y)`, the 2 from programmable constant 0. Where the first step's `t = x * y - 2` is not negative
/// (it is NaN when x is zero or infinite) the estimate is the result. `$x` is not kept; `$t` and `$y1` are used on
/// the way.
macro_rules! reciprocal_iter_2 {
    (x: $x:expr, y: $y:expr, t: $t:expr, y1: $y1:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        // t = x * y - 2, and the first step, y1 = y * -t - 0: the -0 is loaded into the LReg y1 takes.
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $t, mode: MAD_NEGATE_C });
        tti!(SfpLoadI { lreg: $y1, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $t, b: $y, c: $y1, dest: $y1, mode: MAD_NEGATE_A });
        // Where t < 0 (SFPGT: 0 > t), the second step. The compiler folds its two negations into one: 2 - x * y1
        // goes to x's LReg, and y = y1 * that - 0, with the -0 in t's LReg.
        tti!(SfpGt { imm: 0, src: $t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMad { a: $x, b: $y1, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_A });
        tti!(SfpLoadI { lreg: $t, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $y1, b: $x, c: $t, dest: $y, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

/// `1 / $x` into `$y` (sfpu_reciprocal_iter with `max_iter` 1): SFPARECIP's estimate and one Newton step, skipped
/// where `t = x * y - 2` is not negative. `$x` is not kept: it takes t. `$z` is used on the way.
macro_rules! reciprocal_iter_1 {
    (x: $x:expr, y: $y:expr, z: $z:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_C });
        // Where t < 0 (SFPGT: 0 > t): y = y * -t - 0.
        tti!(SfpGt { imm: 0, src: $x, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: $z, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $x, b: $y, c: $z, dest: $y, mode: MAD_NEGATE_A });
        tti!(ALL_LANES);
    };
}

// The 32-bit Dst arm --------------------------------------------------------------------------------------------------

/// The LRegs of the fp32 arm's values.
struct Fp32Regs {
    /// The exponential's constants that are loaded once, before the vectors.
    neg_ln2_hi: u32,
    p0: u32,
    p1: u32,
    /// The vector, negated in place.
    x: u32,
    /// What `exp_fp32_accurate!` uses on the way.
    j: u32,
    jf: u32,
    f0: u32,
    lo: u32,
    f: u32,
    k: u32,
    /// `exp(-x)`, then `1 + exp(-x)`.
    e: u32,
    /// The reciprocal of that: the result. Then what `reciprocal_iter_2!` uses on the way.
    y: u32,
    t: u32,
    y1: u32,
}

/// More than `UNROLL` vectors: every vector of the loop.
const FP32_LOOP: Fp32Regs =
    Fp32Regs { neg_ln2_hi: 2, p0: 3, p1: 1, x: 0, j: 5, jf: 6, f0: 0, lo: 4, f: 4, k: 7, e: 0, y: 4, t: 6, y1: 5 };

/// No more than `UNROLL` vectors: all but the last.
const FP32_UNROLLED: Fp32Regs =
    Fp32Regs { neg_ln2_hi: 5, p0: 0, p1: 4, x: 1, j: 3, jf: 6, f0: 1, lo: 2, f: 2, k: 7, e: 1, y: 2, t: 6, y1: 3 };

/// The last of them: the three constants are where they were loaded, and their LRegs (and the vector's) are taken
/// over as each has been read.
const FP32_UNROLLED_LAST: Fp32Regs =
    Fp32Regs { jf: 2, f0: 5, lo: 1, f: 1, k: 4, e: 0, y: 1, t: 3, y1: 2, ..FP32_UNROLLED };

/// The three constants calculate_sigmoid keeps in LRegs over its vectors when Dst is 32-bit (its `HoistedIf`
/// declarations), into the LRegs of `$r`, an `Fp32Regs`.
macro_rules! fp32_constants {
    ($r:ident) => {
        tti!(load_low($r.neg_ln2_hi, EXP_FP32_NEG_LN2_HI));
        tti!(load_high($r.neg_ln2_hi, EXP_FP32_NEG_LN2_HI));
        tti!(SfpLoadI { lreg: $r.p0, format: ImmFormat::Fp16, imm: EXP_FP32_P0_FP16 });
        tti!(load_low($r.p1, EXP_FP32_P1));
        tti!(load_high($r.p1, EXP_FP32_P1));
    };
}

/// One vector to its sigmoid, through the LRegs of `$r`, an `Fp32Regs` (the loop body of calculate_sigmoid around
/// _sfpu_sigmoid_core_ with `is_fp32_acc_to_dest_mode` true).
macro_rules! fp32_vector {
    ($r:ident) => {
        tti!(dst_load($r.x, 0));
        tti!(SfpMov { src: $r.x, dest: $r.x, mode: MOV_NEGATE });
        exp_fp32_accurate!(
            a: $r.x, neg_ln2_hi: $r.neg_ln2_hi, p0: $r.p0, p1: $r.p1, j: $r.j, jf: $r.jf, f0: $r.f0, lo: $r.lo,
            f: $r.f, k: $r.k, y: $r.e
        );
        tti!(SfpAdd { a: LREG_ONE, b: $r.e, c: LREG_ONE, dest: $r.e, mode: MAD_NONE });
        reciprocal_iter_2!(x: $r.e, y: $r.y, t: $r.t, y1: $r.y1);
        tti!(dst_store($r.y, 0));
        tti!(NEXT_VECTOR);
    };
}

/// `iterations` vectors, Dst 32-bit (calculate_sigmoid around _sfpu_sigmoid_core_ with `is_fp32_acc_to_dest_mode`
/// true). The C++ kernel's launches on record are of 32 vectors and of 8; other counts are taken to follow the same
/// two patterns.
fn calculate_fp32(iterations: u32) {
    if iterations > UNROLL {
        fp32_constants!(FP32_LOOP);
        for _ in 0..iterations {
            fp32_vector!(FP32_LOOP);
        }
    } else if iterations > 0 {
        fp32_constants!(FP32_UNROLLED);
        for _ in 1..iterations {
            fp32_vector!(FP32_UNROLLED);
        }
        fp32_vector!(FP32_UNROLLED_LAST);
    }
}

// The 16-bit Dst arm --------------------------------------------------------------------------------------------------

/// The LRegs of the bf16 arm's values.
struct Bf16Regs {
    /// The exponential's polynomial, loaded once, before the vectors.
    c0: u32,
    c1: u32,
    c2: u32,
    /// The vector.
    x: u32,
    /// `exp_21f_bf16_of_negated!`'s constants and exponent on the way, then its result, `exp(-x)`.
    k: u32,
    /// What it uses on the way.
    p: u32,
    /// `1 + exp(-x)`.
    d: u32,
    /// The reciprocal of that: the result. Then what `reciprocal_iter_1!` uses on the way.
    y: u32,
    z: u32,
}

/// Every vector of the loop over more than `UNROLL` vectors. No launch of the C++ kernel with a 16-bit Dst and fewer
/// vectors is on record, so those go through these LRegs too.
const BF16_LOOP: Bf16Regs = Bf16Regs { c0: 3, c1: 2, c2: 1, x: 0, k: 4, p: 5, d: 0, y: 4, z: 5 };

/// `iterations` vectors, Dst 16-bit (calculate_sigmoid around _sfpu_sigmoid_core_ with `is_fp32_acc_to_dest_mode`
/// false): the polynomial's coefficients are loaded once, and a result is rounded to the nearest BF16 for the store,
/// which truncates.
fn calculate_bf16(iterations: u32) {
    const R: Bf16Regs = BF16_LOOP;
    tti!(load_low(R.c0, EXP_21F_C0));
    tti!(load_high(R.c0, EXP_21F_C0));
    tti!(load_low(R.c1, EXP_21F_C1));
    tti!(load_high(R.c1, EXP_21F_C1));
    tti!(load_low(R.c2, EXP_21F_C2));
    tti!(load_high(R.c2, EXP_21F_C2));
    for _ in 0..iterations {
        tti!(dst_load(R.x, 0));
        exp_21f_bf16_of_negated!(val: R.x, k: R.k, p: R.p, c0: R.c0, c1: R.c1, c2: R.c2);
        tti!(SfpAdd { a: LREG_ONE, b: R.k, c: LREG_ONE, dest: R.d, mode: MAD_NONE });
        reciprocal_iter_1!(x: R.d, y: R.y, z: R.z);
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: R.y,
            dest: R.y,
            mode: STOCH_FP32_TO_BF16
        });
        tti!(dst_store(R.y, 0));
        tti!(NEXT_VECTOR);
    }
}
