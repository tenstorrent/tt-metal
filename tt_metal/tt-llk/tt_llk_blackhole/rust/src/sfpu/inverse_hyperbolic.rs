// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_log1p.h, which carries this notice:
//
// The log1p(x) code is derived from code by Norbert Juffa.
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

//! The inverse hyperbolic functions of a float tile: atanh, asinh and acosh (ckernel_sfpu_trigonometry.h, and for a
//! whole BF16 tile ckernel_sfpu_asinh_bf16.h and ckernel_sfpu_acosh_bf16.h with the headers those two include).
//!
//! The kernels of ckernel_sfpu_trigonometry.h take each function through `log1p(a) = ln(1 + a)`, with an argument
//! that keeps its precision where the function is near zero:
//! - `atanh(x) = sign(x) * 0.5 * log1p(2|x| / (1 - |x|))`;
//! - `asinh(x) = sign(x) * log1p(|x| + x^2 / (1 + sqrt(1 + x^2)))`, and `|x| * P(x^2)` where `|x| < 0.75`;
//! - `acosh(x) = log1p((x - 1) + sqrt((x - 1) * (x + 1)))`.
//!
//! From 2^28 on, where `x^2 + 1` and `x^2 - 1` are `x^2` in FP32 and `x^2` itself comes to overflow, asinh and acosh
//! are `ln(2|x|) = ln(2) + log1p(|x| - 1)`. A vector's argument is stored to Dst and log1p loads it from there, as in
//! the C++ kernels, which cut the calculation in two that way for the compiler's register allocation.
//!
//! A whole tile of BF16 data takes asinh and acosh through another kernel each, fitted to that precision: a
//! polynomial or a rational function over the middle of the range, and a logarithm beyond it.
//!
//! The functions the C++ kernels call (the logarithm, the square root, the reciprocals) are inlined there, and the
//! compiler gives each inlined copy its own LRegs, around what the caller holds at that point. So they are macros
//! here, and take the LRegs of the copy they stand for: one by one, or as a constant that names them.
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

// Values exact as BF16, each the 16 bits of the instruction that takes it.
const HALF_BF16: u32 = 0x3f00; // 0.5
const THREE_QUARTERS_BF16: u32 = 0x3f40; // 0.75
const ONE_AND_A_HALF_BF16: u32 = 0x3fc0; // 1.5
const NEG_QUARTER_BF16: u32 = 0xbe80; // -0.25
const NEG_HALF_BF16: u32 = 0xbf00; // -0.5
const NEG_FOUR_BF16: u32 = 0xc080; // -4.0
const NEG_ZERO_BF16: u32 = 0x8000; // -0.0
const INFINITY_BF16: u32 = 0x7f80; // +infinity
const NAN_BF16: u32 = 0x7fc0; // a quiet NaN
/// 2^28 (LOG1P_LARGE): from here on asinh and acosh are `ln(2|x|)`.
const LOG1P_LARGE_BF16: u32 = 0x4d80;

/// `ln(2)` (LN2), and `ln(2) * 2^-23` (log1p_init's LOG_TWO * TWO_TO_M23).
const LN2: u32 = 0x3f31_7218;
const LN2_BY_2_POW_23: u32 = 0x33b1_7218;

/// -1 as the 12-bit immediate of SFPDIVP2 (the exponent one down: a half) and of SFPSHFT (one bit to the right).
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;
/// -255 as SFPIADD's 12-bit immediate: 255 is the exponent field of an infinity and of a NaN.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// The lanes the compares left out, in place of the ones they picked (sfpi's `v_elseif` and `v_else`).
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };
/// The lane flags onto the flag stack and back from it (around a `v_if` inside another).
const PUSH_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH };
const POP_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP };

/// LReg `$lreg` takes the 32 bits `$bits`, the low half and then the high half: how sfpi loads a constant that is
/// exact neither as BF16 nor as FP16.
macro_rules! load_bits {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// A Horner step, `$r = $r * $x + $bits`: the coefficient goes through LReg `$c`.
macro_rules! horner {
    ($r:expr, $x:expr, $c:expr, $bits:expr) => {
        load_bits!($c, $bits);
        tti!(SfpMad { a: $r, b: $x, c: $c, dest: $r, mode: MAD_NONE });
    };
}

/// LReg `$r`, an FP32 value, to the nearest BF16, for a store that truncates to 16 bits (sfpi's
/// `convert<vFloat16b>(r, RoundMode::Nearest)`); the result goes to LReg `$dest`. The instruction's `b` is not read.
macro_rules! convert_to_bf16 {
    ($r:expr, $dest:expr) => {
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $r,
            dest: $dest,
            mode: STOCH_FP32_TO_BF16
        });
    };
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_asinh, bf16_dest_acosh): the formats the whole-tile kernels are
/// fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

// The logarithm (a copy of ckernel_sfpu_log1p.h's log1p_init and calculate_log1p_fp32) -------------------------------

// The polynomial of log1p for a 32-bit Dst, `m + m^2 * P(m)`, by the power of m each coefficient has in `m^2 * P(m)`.
// The powers 10 to 5 are exact as FP16 and loaded where they are used, 4 and 3 are programmable constants, and 2 is
// -0.5.
const LOG1P_FP32_P10_FP16: u32 = 0xaa4b; // -0x1.92cp-5
const LOG1P_FP32_P9_FP16: u32 = 0x2ee1; // 0x1.b84p-4
const LOG1P_FP32_P8_FP16: u32 = 0xb031; // -0x1.0c4p-3
const LOG1P_FP32_P7_FP16: u32 = 0x309d; // 0x1.274p-3
const LOG1P_FP32_P6_FP16: u32 = 0xb154; // -0x1.55p-3
const LOG1P_FP32_P5_FP16: u32 = 0x3266; // 0x1.998p-3
const LOG1P_FP32_P4: u32 = 0xbe80_000d; // -0x1.00001ap-2
const LOG1P_FP32_P3: u32 = 0x3eaa_aab9; // 0x1.555572p-2

// The polynomial for a 16-bit Dst: the power 4 is -0.25, and 3 and 2 are programmable constants, both exact as FP16.
const LOG1P_BF16_P3_FP16: u32 = 0x35d1; // 0x1.744p-2
const LOG1P_BF16_P2_FP16: u32 = 0xb802; // -0x1.008p-1

/// The row counters to zero, and the constants `log1p!` reads from the programmable LRegs (log1p_init):
/// `ln(2) * 2^-23`, and two coefficients of the polynomial that fits the Dst format.
fn log1p_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, LN2_BY_2_POW_23);
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM1, LOG1P_FP32_P4);
        set_prgm_float(LREG_PRGM2, LOG1P_FP32_P3);
    } else {
        // sfpi loads a value exact as FP16 in one SFPLOADI.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: LOG1P_BF16_P3_FP16 });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM1, mode: CONFIG_FROM_LREG0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: LOG1P_BF16_P2_FP16 });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM2, mode: CONFIG_FROM_LREG0 });
    }
}

/// The LRegs of one compiled copy of calculate_log1p_fp32. Every copy here loads the argument `a` into LReg 5 and
/// leaves the result `r` in LReg 0; with a 32-bit Dst, LReg 7 takes the polynomial's last coefficient.
struct Log1p {
    /// The polynomial for a 32-bit Dst, of degree 8, rather than the one for a 16-bit Dst, of degree 2.
    fp32: bool,
    /// `u = a + 1`.
    u: u32,
    /// `e`, the exponent bits `u` has over 0.75, and at the end `e` as a float.
    e: u32,
    /// `m`, and after the polynomial +infinity and what the test against it leaves.
    m: u32,
    /// The constants on their way: -4, -0.25 and, with a 32-bit Dst, the coefficients loaded where they are used. Then
    /// `s = m * m`.
    c: u32,
    /// `s' = -4 * 2^-k`.
    sp: u32,
    /// `t = 2^-k - 1`.
    t: u32,
    /// `|e|`, as an integer and then as a float.
    abs_e: u32,
}

/// The copy in calculate_atanh for a 16-bit Dst.
const LOG1P_BF16: Log1p = Log1p { fp32: false, u: 3, e: 1, m: 4, c: 5, sp: 7, t: 7, abs_e: 6 };
/// The copy in calculate_atanh and calculate_acosh for a 32-bit Dst, both of which hold their input in LReg 3.
const LOG1P_FP32: Log1p = Log1p { fp32: true, u: 4, e: 2, m: 1, c: 6, sp: 5, t: 6, abs_e: 5 };
/// The copy in calculate_asinh for a 32-bit Dst, which holds its input in LReg 2.
const LOG1P_FP32_ASINH: Log1p = Log1p { e: 3, ..LOG1P_FP32 };

/// LReg 0 takes `ln(1 + a)` of the vector `a` at the row counter, in the LRegs of the copy `$f`
/// (calculate_log1p_fp32 on `dst_reg[0]`).
///
/// With `u = 1 + a` taken as `2^k * t'`, `t'` in [0.75, 1.5), the result is `k * ln(2) + log1p(m)` for
/// `m = t' - 1`. `k` is carried as `e = k << 23`, the bits it has in a float's exponent field, so that `2^-k * a`
/// and `-4 * 2^-k` are integer subtracts of `e`; `m` is made from `a`, not from `u`, whose sum has lost `a`'s low
/// bits: `m = 2^-k * a + (2^-k - 1)`. A `u` below zero gives NaN, and +infinity and NaN give themselves.
macro_rules! log1p {
    // A Horner step of the polynomial for a 32-bit Dst, `r = r * m + coefficient`, the coefficient exact as FP16.
    (@horner_fp16 $f:expr, $coefficient:expr) => {
        tti!(SfpLoadI { lreg: $f.c, format: ImmFormat::Fp16, imm: $coefficient });
        tti!(SfpMad { a: 0, b: $f.m, c: $f.c, dest: 0, mode: MAD_NONE });
    };
    ($f:expr) => {
        tti!(dst_load(5, 0));
        // u = 1 * a + 1.
        tti!(SfpAdd { a: LREG_ONE, b: 5, c: LREG_ONE, dest: $f.u, mode: MAD_NONE });
        // r = NaN, which the lanes with u below zero keep.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
        // v_if (u >= 0), as 0 <= u.
        tti!(SfpLe { imm: 0, src: $f.u, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // e = the bits of u less the bits of 0.75, mantissa cleared (SFPIADD subtracts `dest` from `src`).
        tti!(SfpLoadI { lreg: $f.e, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
        tti!(SfpIAdd { imm: 0, src: $f.u, dest: $f.e, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetMan { imm: 0, src: $f.e, dest: $f.e, mode: SFPSETMAN_IMM });
        // m = the bits of a less e: 2^-k * a.
        tti!(SfpMov { src: $f.e, dest: $f.m, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: 5, dest: $f.m, mode: IADD_SUB | IADD_CC_NONE });
        // s' = the bits of -4 less e: -4 * 2^-k.
        tti!(SfpLoadI { lreg: $f.c, format: ImmFormat::Bf16, imm: NEG_FOUR_BF16 });
        tti!(SfpMov { src: $f.e, dest: $f.sp, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: $f.c, dest: $f.sp, mode: IADD_SUB | IADD_CC_NONE });
        // t = -0.25 * s' - 1.
        tti!(SfpLoadI { lreg: $f.c, format: ImmFormat::Bf16, imm: NEG_QUARTER_BF16 });
        tti!(SfpMad { a: $f.c, b: $f.sp, c: LREG_NEG_ONE, dest: $f.t, mode: MAD_NONE });
        tti!(SfpAbs { imm: 0, src: $f.e, dest: $f.abs_e, mode: SFPABS_INT });
        // m = 1 * m + t.
        tti!(SfpAdd { a: LREG_ONE, b: $f.m, c: $f.t, dest: $f.m, mode: MAD_NONE });
        // r = P(m), and between its steps |e| as a float and s = m * m.
        if $f.fp32 {
            tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: LOG1P_FP32_P10_FP16 });
            log1p!(@horner_fp16 $f, LOG1P_FP32_P9_FP16);
            log1p!(@horner_fp16 $f, LOG1P_FP32_P8_FP16);
            log1p!(@horner_fp16 $f, LOG1P_FP32_P7_FP16);
            log1p!(@horner_fp16 $f, LOG1P_FP32_P6_FP16);
            log1p!(@horner_fp16 $f, LOG1P_FP32_P5_FP16);
            tti!(SfpCast { src: $f.abs_e, dest: $f.abs_e, mode: SFPCAST_SM32_TO_FP32_RNE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: $f.m, b: $f.m, c: LREG_ZERO, dest: $f.c, mode: MAD_NONE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
            tti!(SfpLoadI { lreg: 7, format: ImmFormat::Bf16, imm: NEG_HALF_BF16 });
            tti!(SfpMad { a: 0, b: $f.m, c: 7, dest: 0, mode: MAD_NONE });
        } else {
            tti!(SfpCast { src: $f.abs_e, dest: $f.abs_e, mode: SFPCAST_SM32_TO_FP32_RNE });
            // The polynomial's top coefficient is the -0.25 still in its LReg.
            tti!(SfpMad { a: $f.c, b: $f.m, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: $f.m, b: $f.m, c: LREG_ZERO, dest: $f.c, mode: MAD_NONE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
        }
        // |e| as a float takes e's sign, in e's LReg (SFPSETSGN: the sign is `dest`'s).
        tti!(SfpSetSgn { imm: 0, src: $f.abs_e, dest: $f.e, mode: SETSGN_FROM_DEST });
        // r = r * s + m.
        tti!(SfpMad { a: 0, b: $f.c, c: $f.m, dest: 0, mode: MAD_NONE });
        // +infinity takes m's LReg.
        tti!(SfpLoadI { lreg: $f.m, format: ImmFormat::Bf16, imm: INFINITY_BF16 });
        // r = e * ln(2) * 2^-23 + r.
        tti!(SfpMad { a: $f.e, b: LREG_PRGM0, c: 0, dest: 0, mode: MAD_NONE });
        // Where the bits of u are not below +infinity's (u is +infinity or NaN), r = u. The flags the subtract sets
        // narrow the lanes of the v_if above, so no flag stack is used and one SFPENCC ends both.
        tti!(SfpIAdd { imm: 0, src: $f.u, dest: $f.m, mode: IADD_SUB | IADD_CC_GTE0 });
        tti!(SfpMov { src: $f.u, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
    };
}

// The reciprocals and the square root ---------------------------------------------------------------------------------

/// LReg `$y` takes the reciprocal of LReg `$x`, a value above zero (_sfpu_reciprocal_gt0_): SFPARECIP's
/// approximation, then one Newton-Raphson step, `y = y * e + y` with `e = 1 - x * y`, or two with a 32-bit Dst.
/// The last step's `e` takes the input's LReg; the first of two goes to LReg `$e`.
macro_rules! reciprocal_gt0 {
    ($is_fp32_dest_acc_en:expr, $x:expr, $y:expr, $e:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        if $is_fp32_dest_acc_en {
            tti!(SfpMad { a: $x, b: $y, c: LREG_ONE, dest: $e, mode: MAD_NEGATE_A });
            tti!(SfpMad { a: $y, b: $e, c: $y, dest: $y, mode: MAD_NONE });
        }
        tti!(SfpMad { a: $x, b: $y, c: LREG_ONE, dest: $x, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: $y, b: $x, c: $y, dest: $y, mode: MAD_NONE });
    };
}

/// LReg `$y` takes the reciprocal of LReg `$x`: SFPARECIP's approximation and two Newton-Raphson steps (a copy of
/// ckernel_sfpu_recip.h's sfpu_reciprocal_iter<2>, in its form for any input). Programmable constant 0 must hold
/// 2.0. LReg `$x` does not keep the input, and LReg `$t` and `$y1` are used on the way.
///
/// A step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where
/// the input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the approximation.
macro_rules! reciprocal_iter {
    ($x:expr, $y:expr, $t:expr, $y1:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $t, mode: MAD_NEGATE_C });
        // The -0.0 of the first step's `- 0.0`; the step's result takes its LReg.
        tti!(SfpLoadI { lreg: $y1, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        // The first step is made in every lane.
        tti!(SfpMad { a: $t, b: $y, c: $y1, dest: $y1, mode: MAD_NEGATE_A });
        // v_if (t < 0), as 0 > t.
        tti!(SfpGt { imm: 0, src: $t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // The second step's `-t`, as `2 - x * y1`, in the input's LReg.
        tti!(SfpMad { a: $x, b: $y1, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_A });
        // The second step's -0.0, in the LReg the first `t` leaves free.
        tti!(SfpLoadI { lreg: $t, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: $y1, b: $x, c: $t, dest: $y, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

/// The seed of the reciprocal square root: `y = 0x5f1110a0 - (x >> 1)`, on the bits of `x`.
const RSQRT_MAGIC: u32 = 0x5f11_10a0;

/// The LRegs of one compiled copy of _sfpu_sqrt_ge0_ for a 32-bit Dst. Every copy here leaves the root in LReg 0.
struct Sqrt {
    /// The input, held to the end.
    x: u32,
    /// `x / 2`.
    half_x: u32,
    /// The seed's constant.
    magic: u32,
    /// `y`, the reciprocal of the root: its seed, and where each of the three steps leaves it.
    y: [u32; 4],
    /// A step's `x / 2 * y`, and then its factor `1.5 - x / 2 * y * y`.
    t: [u32; 3],
    /// A step's 1.5.
    c: [u32; 3],
    /// `a = x * y`, the root before its own step.
    a: u32,
    /// `x - a * a`, and then half of it.
    d: u32,
}

/// The copy in calculate_asinh, of `x^2 + 1`.
const SQRT_ASINH: Sqrt = Sqrt { x: 4, half_x: 5, magic: 0, y: [6, 0, 0, 5], t: [0, 6, 5], c: [7, 7, 6], a: 6, d: 0 };
/// The copy in calculate_acosh, of `(x + 1) * (x - 1)`.
const SQRT_ACOSH: Sqrt = Sqrt { x: 2, half_x: 4, magic: 5, y: [0, 0, 0, 0], t: [5, 5, 4], c: [6, 6, 5], a: 5, d: 4 };

/// LReg 0 takes the square root of a value that is not negative, in the LRegs of the copy `$f` (_sfpu_sqrt_ge0_
/// with a 32-bit Dst: three steps on the reciprocal of the root; the two-step form for a 16-bit Dst is not here).
/// It reads no programmable constant: log1p has all three.
///
/// `y`, about `1 / sqrt(x)`, starts from the seed and takes Newton-Raphson steps. The root is then `a = x * y`
/// with one step of its own, folded as `a + 0.5 * (x - a * a) * y`. At zero `y` is infinite and the product NaN:
/// the root there is set to zero.
macro_rules! sqrt_ge0 {
    // Step `$i`: y = y * (1.5 - x / 2 * y * y).
    (@step $f:expr, $i:expr) => {
        tti!(SfpMul { a: $f.half_x, b: $f.y[$i], c: LREG_ZERO, dest: $f.t[$i], mode: MAD_NONE });
        tti!(SfpLoadI { lreg: $f.c[$i], format: ImmFormat::Bf16, imm: ONE_AND_A_HALF_BF16 });
        tti!(SfpMad { a: $f.t[$i], b: $f.y[$i], c: $f.c[$i], dest: $f.t[$i], mode: MAD_NEGATE_A });
        tti!(SfpMul { a: $f.y[$i], b: $f.t[$i], c: LREG_ZERO, dest: $f.y[$i + 1], mode: MAD_NONE });
    };
    ($f:expr) => {
        // x / 2: the exponent one down.
        tti!(SfpDivP2 { imm: MINUS_1, src: $f.x, dest: $f.half_x, mode: SFPDIVP2_ADD });
        // The seed: the constant less the bits of x shifted right by one (SFPIADD subtracts `dest` from `src`).
        tti!(SfpShft { imm: MINUS_1, src: $f.x, dest: $f.y[0], mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
        load_bits!($f.magic, RSQRT_MAGIC);
        tti!(SfpIAdd { imm: 0, src: $f.magic, dest: $f.y[0], mode: IADD_SUB | IADD_CC_NONE });
        sqrt_ge0!(@step $f, 0);
        sqrt_ge0!(@step $f, 1);
        sqrt_ge0!(@step $f, 2);
        // a = x * y.
        tti!(SfpMul { a: $f.x, b: $f.y[3], c: LREG_ZERO, dest: $f.a, mode: MAD_NONE });
        // a = a + 0.5 * (x - a * a) * y.
        tti!(SfpMad { a: $f.a, b: $f.a, c: $f.x, dest: $f.d, mode: MAD_NEGATE_A });
        tti!(SfpMulI { imm: HALF_BF16, dest: $f.d, mode: MAD_NONE });
        tti!(SfpMad { a: $f.d, b: $f.y[3], c: $f.a, dest: 0, mode: MAD_NONE });
        // v_if (x == 0) inside the caller's v_if: a = 0.
        tti!(PUSH_LANES);
        tti!(SfpSetCc { imm: 0, src: $f.x, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(POP_LANES);
    };
}

// The inits -----------------------------------------------------------------------------------------------------------

/// The row counters to zero and log1p's constants, for asinh and acosh (init_inverse_hyperbolic). Follows the
/// frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    log1p_init(is_fp32_dest_acc_en);
}

/// The same, for atanh (init_atanh). Follows the frame's `init`.
pub fn atanh_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    log1p_init(is_fp32_dest_acc_en);
}

// atanh ---------------------------------------------------------------------------------------------------------------

/// The LRegs calculate_atanh's loop body is compiled to for one Dst format. Both forms keep `|x|` and then the
/// result in LReg 0, and the reciprocal in LReg 1.
struct Atanh {
    /// A 32-bit Dst: two steps in the reciprocal, log1p's long polynomial, and no rounding of the result.
    fp32: bool,
    /// The input, held to the end for its sign and for the tests of its magnitude.
    inp: u32,
    /// `den = 1 - |x|`.
    den: u32,
    /// The `e` of the first of the reciprocal's two steps (see `reciprocal_gt0!`); a 16-bit Dst has one step.
    e: u32,
    log1p: Log1p,
}

const ATANH_BF16: Atanh = Atanh { fp32: false, inp: 2, den: 3, e: 0, log1p: LOG1P_BF16 };
const ATANH_FP32: Atanh = Atanh { fp32: true, inp: 3, den: 2, e: 4, log1p: LOG1P_FP32 };

/// The vector at the row counter to its inverse hyperbolic tangent, in the form `$f`, and the row counter to the
/// next vector (calculate_atanh's loop body).
macro_rules! atanh_vector {
    ($f:expr) => {
        tti!(dst_load($f.inp, 0));
        // a = |x|, and 0 where |x| >= 1 (as 1 <= a), to keep the formula finite: those lanes are set at the end.
        tti!(SfpAbs { imm: 0, src: $f.inp, dest: 0, mode: SFPABS_FLOAT });
        tti!(SfpLe { imm: 0, src: 0, dest: LREG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        // den = -(1 * a) + 1, then a + a = 1 * a + a.
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: $f.den, mode: MAD_NEGATE_A });
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: 0, dest: 0, mode: MAD_NONE });
        reciprocal_gt0!($f.fp32, $f.den, 1, $f.e);
        // log1p's argument, 2a / (1 - a), goes through Dst.
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(dst_store(0, 0));
        log1p!($f.log1p);
        // res = 0.5 * log1p, with the input's sign: the input is copied to LReg 1, and SFPSETSGN keeps `dest`'s sign.
        tti!(SfpMulI { imm: HALF_BF16, dest: 0, mode: MAD_NONE });
        tti!(SfpMov { src: $f.inp, dest: 1, mode: MOV_ALL_LANES });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_FROM_DEST });
        // v_if (|x| > 1): res = NaN. LReg 0 holds |x| for the compare, and takes res back from LReg 1 after it.
        tti!(SfpAbs { imm: 0, src: $f.inp, dest: 0, mode: SFPABS_FLOAT });
        tti!(SfpGt { imm: 0, src: LREG_ONE, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
        // v_elseif (|x| == 1), as 1 <= |x| and |x| <= 1: res = infinity with the input's sign.
        tti!(OTHER_LANES);
        tti!(SfpAbs { imm: 0, src: $f.inp, dest: 1, mode: SFPABS_FLOAT });
        tti!(SfpLe { imm: 0, src: 1, dest: LREG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpLe { imm: 0, src: LREG_ONE, dest: 1, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: INFINITY_BF16 });
        tti!(SfpMov { src: $f.inp, dest: 0, mode: MOV_NONE });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(ALL_LANES);
        if !$f.fp32 {
            convert_to_bf16!(0, 0);
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    };
}

/// `iterations` vectors to their inverse hyperbolic tangent (calculate_atanh; its APPROXIMATION_MODE selects
/// nothing): NaN where `|x| > 1`, and infinity with the input's sign where `|x| == 1`.
pub fn atanh(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            atanh_vector!(ATANH_FP32);
        } else {
            atanh_vector!(ATANH_BF16);
        }
    }
}

// asinh ---------------------------------------------------------------------------------------------------------------

// The polynomial of asinh below 0.75, `|x| * P(x^2)`, by the power of x^2; the power 0 is 1.
const ASINH_SMALL_P6: u32 = 0x3b8f_5f25; // 4.375355784e-03
const ASINH_SMALL_P5: u32 = 0xbc73_477b; // -1.484858524e-02
const ASINH_SMALL_P4: u32 = 0x3ce4_2d42; // 2.785361186e-02
const ASINH_SMALL_P3: u32 = 0xbd34_f3c5; // -4.417778924e-02
const ASINH_SMALL_P2: u32 = 0x3d99_839d; // 7.495806366e-02
const ASINH_SMALL_P1: u32 = 0xbe2a_aa4a; // -1.666652262e-01

/// `iterations` vectors to their inverse hyperbolic sine (calculate_asinh; its APPROXIMATION_MODE selects nothing).
///
/// Ported are the two forms the test runs: the whole-tile kernel for a 16-bit Dst read as BF16, and the loop below as
/// compiled for a 32-bit Dst. The loop's form for any other 16-bit Dst (two steps in the square root, one in the
/// reciprocal, log1p's short polynomial, a rounding before the store) is not here.
pub fn asinh(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        asinh_bf16();
        return;
    }
    llk_assert!(is_fp32_dest_acc_en);
    for _ in 0..iterations {
        // The input stays in LReg 2 to the end, for its sign and its square.
        tti!(dst_load(2, 0));
        // a = |x|, in LReg 3 up to log1p, and arg = a - 1 = 1 * a + -1, in LReg 1.
        tti!(SfpAbs { imm: 0, src: 2, dest: 3, mode: SFPABS_FLOAT });
        tti!(SfpAdd { a: LREG_ONE, b: 3, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
        // v_if (a < 2^28), as 2^28 > a: arg = a + x^2 / (1 + sqrt(x^2 + 1)). The other lanes keep a - 1.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: LOG1P_LARGE_BF16 });
        tti!(SfpGt { imm: 0, src: 3, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpMad { a: 2, b: 2, c: LREG_ONE, dest: 4, mode: MAD_NONE });
        sqrt_ge0!(SQRT_ASINH);
        // x^2 again, in LReg 5, and 1 + root = 1 * root + 1 in the root's LReg.
        tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        reciprocal_gt0!(true, 0, 4, 6);
        tti!(SfpMad { a: 5, b: 4, c: 3, dest: 1, mode: MAD_NONE });
        tti!(ALL_LANES);
        // log1p's argument goes through Dst.
        tti!(dst_store(1, 0));
        log1p!(LOG1P_FP32_ASINH);
        // |x| again: log1p left it no LReg.
        tti!(SfpAbs { imm: 0, src: 2, dest: 3, mode: SFPABS_FLOAT });
        // v_if (a >= 2^28), as 2^28 <= a: res = 1 * res + ln(2).
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: LOG1P_LARGE_BF16 });
        tti!(SfpLe { imm: 0, src: 3, dest: 1, mode: SFPCMP_SET_CC });
        load_bits!(1, LN2);
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: 1, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        // v_if (a < 0.75), as 0.75 > a: res = a * P(x^2), with s = x^2 in LReg 4 and p in LReg 1.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
        tti!(SfpGt { imm: 0, src: 3, dest: 1, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
        load_bits!(1, ASINH_SMALL_P6);
        horner!(1, 4, 5, ASINH_SMALL_P5);
        horner!(1, 4, 5, ASINH_SMALL_P4);
        horner!(1, 4, 5, ASINH_SMALL_P3);
        horner!(1, 4, 5, ASINH_SMALL_P2);
        horner!(1, 4, 5, ASINH_SMALL_P1);
        // The last coefficient, 1.0, is read from its constant LReg.
        tti!(SfpMad { a: 1, b: 4, c: LREG_ONE, dest: 1, mode: MAD_NONE });
        tti!(SfpMul { a: 3, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        // The input's sign: SFPSETSGN keeps `dest`'s, so the result lands in the input's LReg.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_FROM_DEST });
        tti!(dst_store(2, 0));
        tti!(NEXT_VECTOR);
    }
}

// The whole-tile kernel's fit (AsinhBf16Config). Between -10 and 10 (kLowerBits, kUpperBits) asinh is
// `x * Q(|x|)`, Q of degree 8 (kPositive, by the power of |x|); beyond, `sign(x) * (ln(|x|) + ln(2))` (kAddendBits is
// `LN2`), the logarithm with a polynomial of its own (kLog).
const ASINH_BF16_LOWER_BF16: u32 = 0xc120; // -10.0, exact as BF16
const ASINH_BF16_UPPER_BF16: u32 = 0x4120; // 10.0, exact as BF16
const ASINH_BF16_Q8: u32 = 0xb52d_7ae6; // -6.462636e-07
const ASINH_BF16_Q7: u32 = 0x37f3_512d; // 2.900566e-05
const ASINH_BF16_Q6: u32 = 0xba0e_eaaf; // -5.451841e-04
const ASINH_BF16_Q5: u32 = 0x3bb6_3430; // 5.560420e-03
const ASINH_BF16_Q4: u32 = 0xbd08_126c; // -3.322069e-02
const ASINH_BF16_Q3: u32 = 0x3dec_9997; // 1.155273e-01
const ASINH_BF16_Q2: u32 = 0xbe4f_8e3b; // -2.026910e-01
const ASINH_BF16_Q1: u32 = 0xbb8c_467c; // -4.280863e-03
const ASINH_BF16_Q0: u32 = 0x3f80_336a; // 1.001569
const ASINH_BF16_LOG3: u32 = 0x3e19_60f0; // 1.497838e-01
const ASINH_BF16_LOG2: u32 = 0xbe84_fd79; // -2.597463e-01
const ASINH_BF16_LOG1: u32 = 0x3eac_415e; // 3.364362e-01
const ASINH_BF16_LOG0: u32 = 0xbeff_f282; // -4.998971e-01

/// A BF16 vector of Dst loaded as UInt16, as nan_class_terminal takes it apart: the exponent field in the low eight
/// bits, all ones for an infinity or a NaN, and the mantissa's seven bits above it.
const BF16_RAW_EXPONENT: u32 = 0x00ff;
const BF16_RAW_MANTISSA: u32 = 0x7f00;

/// LReg `$x`, a vector of the pair, held to the range of the fit, -10 to 10; LReg 0 is used on the way.
macro_rules! asinh_bf16_clamp {
    ($x:expr) => {
        // v_if (x < lower), as lower > x.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: ASINH_BF16_LOWER_BF16 });
        tti!(SfpGt { imm: 0, src: $x, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: $x, format: ImmFormat::Bf16, imm: ASINH_BF16_LOWER_BF16 });
        // v_elseif (x > upper).
        tti!(OTHER_LANES);
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: ASINH_BF16_UPPER_BF16 });
        tti!(SfpGt { imm: 0, src: 0, dest: $x, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: $x, format: ImmFormat::Bf16, imm: ASINH_BF16_UPPER_BF16 });
        tti!(ALL_LANES);
    };
}

/// A Horner step of both vectors of the pair, `r = r * |x| + $bits`, on LReg 1 with `|x1|` in LReg 5 and on LReg 0
/// with `|x2|` in LReg 4 (polynomial_transport_rungs): the coefficient is loaded once, into LReg 6.
macro_rules! asinh_bf16_rung {
    ($bits:expr) => {
        load_bits!(6, $bits);
        tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
    };
}

/// The result in LReg `$result` of vector `$d` past the row counter, outside the fit's range
/// (symmetric_direct_log_tail): an infinity gives itself, and a value beyond -10 or 10 gives
/// `ln(|x|) + ln(2)` with its sign. The vector is loaded again, into LReg `$x`; LReg `$mag` takes its magnitude, and
/// LReg 2, 5 and 6 are used on the way.
///
/// The logarithm (selected_direct_log_core) is log1p's scheme on `|x|` itself: `e`, the exponent bits `|x|` has
/// over 0.75, the residual `|x| * 2^-k - 1`, a polynomial of it, and `e * ln(2) * 2^-23`.
macro_rules! asinh_bf16_log_tail {
    ($d:expr, $x:expr, $mag:expr, $result:expr) => {
        push(dst_load($x, $d));
        // v_if (is_inf(x)): the exponent field is 255 (the sign of `exponent - 255`) and the mantissa zero.
        tti!(SfpExExp { imm: 0, src: $x, dest: 2, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 2, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpExMan { imm: 0, src: $x, dest: 2, mode: SFPEXMAN_PAD9 });
        tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: $x, dest: $result, mode: MOV_NONE });
        // v_elseif (x < lower || x > upper): of the other lanes, all but those with lower <= x and x <= upper.
        tti!(OTHER_LANES);
        tti!(PUSH_LANES);
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: ASINH_BF16_LOWER_BF16 });
        tti!(SfpLe { imm: 0, src: $x, dest: 2, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: ASINH_BF16_UPPER_BF16 });
        tti!(SfpLe { imm: 0, src: 2, dest: $x, mode: SFPCMP_SET_CC });
        tti!(OTHER_LANES);
        // magnitude = |x|.
        tti!(SfpSetSgn { imm: 0, src: $x, dest: $mag, mode: SETSGN_IMM });
        // e = the bits of the magnitude less the bits of 0.75, mantissa cleared, in LReg 2.
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
        tti!(SfpIAdd { imm: 0, src: $mag, dest: 2, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetMan { imm: 0, src: 2, dest: 2, mode: SFPSETMAN_IMM });
        // residual = (the bits of the magnitude less e) - 1, in LReg 5.
        tti!(SfpMov { src: 2, dest: 5, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: $mag, dest: 5, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpAdd { a: LREG_ONE, b: 5, c: LREG_NEG_ONE, dest: 5, mode: MAD_NONE });
        // The polynomial, in the magnitude's LReg, and residual + residual^2 * polynomial, in the residual's.
        load_bits!($mag, ASINH_BF16_LOG3);
        horner!($mag, 5, 6, ASINH_BF16_LOG2);
        horner!($mag, 5, 6, ASINH_BF16_LOG1);
        horner!($mag, 5, 6, ASINH_BF16_LOG0);
        tti!(SfpMul { a: 5, b: 5, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
        tti!(SfpMad { a: 6, b: $mag, c: 5, dest: 5, mode: MAD_NONE });
        // e as a float, sign included, in LReg 2.
        tti!(SfpAbs { imm: 0, src: 2, dest: $mag, mode: SFPABS_INT });
        tti!(SfpCast { src: $mag, dest: $mag, mode: SFPCAST_SM32_TO_FP32_RNE });
        tti!(SfpSetSgn { imm: 0, src: $mag, dest: 2, mode: SETSGN_FROM_DEST });
        // ln(|x|) = e * ln(2) * 2^-23 + the rest, and the magnitude of the result, ln(|x|) + ln(2).
        load_bits!($mag, LN2_BY_2_POW_23);
        tti!(SfpMad { a: 2, b: $mag, c: 5, dest: 2, mode: MAD_NONE });
        load_bits!($mag, LN2);
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: $mag, dest: 2, mode: MAD_NONE });
        // The result is that with x's sign: x is copied to the result's LReg, and SFPSETSGN keeps `dest`'s sign.
        tti!(SfpMov { src: $x, dest: $result, mode: MOV_NONE });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: $result, mode: SETSGN_FROM_DEST });
        tti!(POP_LANES);
        tti!(ALL_LANES);
    };
}

/// The result in LReg `$result` of vector `$d` past the row counter to NaN where the input is a NaN of either sign
/// (nan_class_terminal<0>). The vector is loaded again, as UInt16, into LReg 2; LReg 3 and 4 are used on the way.
macro_rules! asinh_bf16_nan {
    ($d:expr, $result:expr) => {
        push(SfpLoad { lreg: 2, format: SfpFormat::UInt16, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * $d });
        // v_if (the exponent field is all ones): (raw ^ 0xff) & 0xff is zero. SFPAND here is `LReg[imm] & src`.
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: BF16_RAW_EXPONENT });
        tti!(SfpMov { src: 2, dest: 3, mode: MOV_ALL_LANES });
        tti!(SfpXor { imm: 0, src: 4, dest: 3, mode: 0 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: BF16_RAW_EXPONENT });
        tti!(SfpAnd { imm: 3, src: 4, dest: 3, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
        // v_if (the mantissa is not zero), which narrows the lanes of the first.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::UInt16, imm: BF16_RAW_MANTISSA });
        tti!(SfpAnd { imm: 2, src: 3, dest: 2, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_NE0 });
        tti!(SfpLoadI { lreg: $result, format: ImmFormat::Bf16, imm: NAN_BF16 });
        tti!(ALL_LANES);
    };
}

/// A whole BF16 tile to its inverse hyperbolic sine (calculate_asinh_bf16: calculate_symmetric_factored_log with
/// AsinhBf16Config), two vectors at a time, sixteen times, each addressed by its place in the tile: the row counter
/// stays. The C++ kernel shortens its calculation with replay records.
#[inline(never)]
fn asinh_bf16() {
    for pair in 0..16 {
        let d = 2 * pair;
        // x1 in LReg 3 and x2 in LReg 2, each held to the fit's range.
        push(dst_load(3, d));
        push(dst_load(2, d + 1));
        asinh_bf16_clamp!(3);
        asinh_bf16_clamp!(2);
        // Q(|x|) of both (symmetric_factored_core_dual): |x1| in LReg 5 and |x2| in LReg 4. The top coefficient is
        // loaded once, into LReg 0; the first step leaves r1 in LReg 1 and r2 in LReg 0.
        tti!(SfpSetSgn { imm: 0, src: 3, dest: 5, mode: SETSGN_IMM });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 4, mode: SETSGN_IMM });
        load_bits!(0, ASINH_BF16_Q8);
        load_bits!(6, ASINH_BF16_Q7);
        tti!(SfpMad { a: 0, b: 5, c: 6, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
        asinh_bf16_rung!(ASINH_BF16_Q6);
        asinh_bf16_rung!(ASINH_BF16_Q5);
        asinh_bf16_rung!(ASINH_BF16_Q4);
        asinh_bf16_rung!(ASINH_BF16_Q3);
        asinh_bf16_rung!(ASINH_BF16_Q2);
        asinh_bf16_rung!(ASINH_BF16_Q1);
        asinh_bf16_rung!(ASINH_BF16_Q0);
        // r = Q(|x|) * x.
        tti!(SfpMul { a: 1, b: 3, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // What lies outside the fit's range, then the NaNs, from the inputs as Dst still has them.
        asinh_bf16_log_tail!(d, 4, 3, 1);
        asinh_bf16_log_tail!(d + 1, 3, 4, 0);
        asinh_bf16_nan!(d, 1);
        asinh_bf16_nan!(d + 1, 0);
        convert_to_bf16!(1, 1);
        convert_to_bf16!(0, 0);
        push(dst_store(1, d));
        push(dst_store(0, d + 1));
    }
}

// acosh ---------------------------------------------------------------------------------------------------------------

/// `iterations` vectors to their inverse hyperbolic cosine (calculate_acosh; its APPROXIMATION_MODE selects
/// nothing): NaN below one.
///
/// Ported are the two forms the test runs: the whole-tile kernel for a 16-bit Dst read as BF16, and the loop below as
/// compiled for a 32-bit Dst. The loop's form for any other 16-bit Dst (two steps in the square root, log1p's short
/// polynomial, a rounding before the store) is not here.
pub fn acosh(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        acosh_bf16();
        return;
    }
    llk_assert!(is_fp32_dest_acc_en);
    for _ in 0..iterations {
        // The input stays in LReg 3 to the end, for the tests of its range.
        tti!(dst_load(3, 0));
        // arg = x - 1 = 1 * x + -1, in LReg 1.
        tti!(SfpAdd { a: LREG_ONE, b: 3, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
        // v_if (x < 2^28), as 2^28 > x: arg = arg + sqrt((x + 1) * arg). The other lanes keep x - 1.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: LOG1P_LARGE_BF16 });
        tti!(SfpGt { imm: 0, src: 3, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpAdd { a: LREG_ONE, b: 3, c: LREG_ONE, dest: 2, mode: MAD_NONE });
        tti!(SfpMul { a: 2, b: 1, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        sqrt_ge0!(SQRT_ACOSH);
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: 0, dest: 1, mode: MAD_NONE });
        tti!(ALL_LANES);
        // log1p's argument goes through Dst.
        tti!(dst_store(1, 0));
        log1p!(LOG1P_FP32);
        // v_if (x >= 2^28), as 2^28 <= x: res = 1 * res + ln(2).
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: LOG1P_LARGE_BF16 });
        tti!(SfpLe { imm: 0, src: 3, dest: 1, mode: SFPCMP_SET_CC });
        load_bits!(1, LN2);
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: 1, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        // v_if (x == 1), as 1 <= x and x <= 1: res = 0.
        tti!(SfpLe { imm: 0, src: 3, dest: LREG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpLe { imm: 0, src: LREG_ONE, dest: 3, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        // v_elseif (x < 1), as 1 > x: res = NaN.
        tti!(OTHER_LANES);
        tti!(SfpGt { imm: 0, src: 3, dest: LREG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// The whole-tile kernel's fit (AcoshBf16Config_source). From 1.015625 to 100 (TT_SELECTED_CORE_LOWER and _UPPER)
// acosh is `N(x) / D(x)`, both of degree 4 (LUT_DATA, by the power of x; D's power 1 is 1). Above, x is taken as
// `2^k * x'` with `x'` in [32, 64) (TT_SELECTED_CORE_REPLAY_BIASED_EXPONENT is the exponent field of 32), and acosh is
// `N(x') / D(x') + k * ln(2)`. From 1 to 1.015625 it is the line `(x - 1) * 16` (TT_SELECTED_CORE_BRIDGE_SLOPE).
const ACOSH_BF16_LOWER_BF16: u32 = 0x3f82; // 1.015625, exact as BF16
const ACOSH_BF16_UPPER_BF16: u32 = 0x42c8; // 100.0, exact as BF16
const ACOSH_BF16_BRIDGE_SLOPE_BF16: u32 = 0x4180; // 16.0, exact as BF16
const ACOSH_BF16_FOLD_EXPONENT: u32 = 132; // the exponent field of 32.0
const ACOSH_BF16_N4: u32 = 0xbcbb_3e80; // -2.2856951e-02
const ACOSH_BF16_N3: u32 = 0xbf3c_b898; // -7.3719168e-01
const ACOSH_BF16_N2: u32 = 0x3f83_9ed0; // 1.0282841
const ACOSH_BF16_N1: u32 = 0x3dd0_2bae; // 1.0164581e-01
const ACOSH_BF16_N0: u32 = 0xbebd_b74e; // -3.7053913e-01
const ACOSH_BF16_D4: u32 = 0xbb5e_a26c; // -3.3971323e-03
const ACOSH_BF16_D3: u32 = 0xbe67_bfbf; // -2.2631739e-01
const ACOSH_BF16_D2: u32 = 0xbebe_3b7a; // -3.7154752e-01
const ACOSH_BF16_D0: u32 = 0xbed1_f746; // -4.1008967e-01

/// 2.0, the constant of the reciprocal's steps.
const TWO: u32 = 0x4000_0000;

/// Less the fold's exponent field, as SFPIADD's 12-bit immediate.
const MINUS_FOLD_EXPONENT: u32 = (-(ACOSH_BF16_FOLD_EXPONENT as i32) as u32) & 0xfff;

/// A whole BF16 tile to its inverse hyperbolic cosine (calculate_acosh_bf16: AcoshBf16Config's tile), a vector at a
/// time, each addressed by its place in the tile: the row counter stays. Programmable constant 0 holds the
/// reciprocal's 2.0 for the length of the call, and log1p's constant again after it.
#[inline(never)]
fn acosh_bf16() {
    set_prgm_float(LREG_PRGM0, TWO);
    for d in 0..32 {
        // The input stays in LReg 1 to the end, for the tests of its range.
        push(dst_load(1, d));
        // The coordinate of the fit, in LReg 3 (selected_core_bridge_prepare): x, with the fold's exponent where
        // x > 100, and at least 1.015625. SFPSWAP leaves the minimum in `b` and the maximum in `a`.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: ACOSH_BF16_UPPER_BF16 });
        tti!(SfpGt { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 1, dest: 3, mode: MOV_ALL_LANES });
        tti!(SfpSetExp { imm: ACOSH_BF16_FOLD_EXPONENT, src: 1, dest: 3, mode: SETEXP_IMM });
        tti!(ALL_LANES);
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: ACOSH_BF16_LOWER_BF16 });
        tti!(SfpSwap { a: 3, b: 0, mode: SWAP_MIN_MAX });
        // N in LReg 0 and D in LReg 2, a Horner step of each in turn (eval_rational_interleaved_numer_denom);
        // D's coefficient 1.0 is read from its constant LReg.
        load_bits!(0, ACOSH_BF16_N4);
        load_bits!(2, ACOSH_BF16_D4);
        horner!(0, 3, 4, ACOSH_BF16_N3);
        horner!(2, 3, 4, ACOSH_BF16_D3);
        horner!(0, 3, 4, ACOSH_BF16_N2);
        horner!(2, 3, 4, ACOSH_BF16_D2);
        horner!(0, 3, 4, ACOSH_BF16_N1);
        tti!(SfpMad { a: 2, b: 3, c: LREG_ONE, dest: 2, mode: MAD_NONE });
        horner!(0, 3, 4, ACOSH_BF16_N0);
        horner!(2, 3, 4, ACOSH_BF16_D0);
        // result = N * (1 / D); the reciprocal lands in the coordinate's LReg.
        reciprocal_iter!(2, 3, 5, 4);
        tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // The ends of the range (selected_core_bridge_finalize).
        // v_if (x < 1), as 1 > x: NaN.
        tti!(SfpGt { imm: 0, src: 1, dest: LREG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
        // v_elseif (x < 1.015625), as 1.015625 > x: (x - 1) * 16. The difference is made in LReg 2, over the
        // compare's constant, and scaled in LReg 0, the result's. The result then moves to LReg 2, in every lane:
        // LReg 0 takes the next compare's constant.
        tti!(OTHER_LANES);
        tti!(PUSH_LANES);
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: ACOSH_BF16_LOWER_BF16 });
        tti!(SfpGt { imm: 0, src: 1, dest: 2, mode: SFPCMP_SET_CC });
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_NEG_ONE, dest: 2, mode: MAD_NONE });
        tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
        tti!(SfpMulI { imm: ACOSH_BF16_BRIDGE_SLOPE_BF16, dest: 0, mode: MAD_NONE });
        tti!(SfpMov { src: 0, dest: 2, mode: MOV_ALL_LANES });
        // v_elseif (x > 100): result = k * ln(2) + result, k the exponent field less the fold's
        // (selected_core_total_exponent_replay).
        tti!(OTHER_LANES);
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: ACOSH_BF16_UPPER_BF16 });
        tti!(SfpGt { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
        tti!(SfpExExp { imm: 0, src: 1, dest: 3, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: MINUS_FOLD_EXPONENT, src: 3, dest: 0, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
        load_bits!(4, LN2);
        tti!(SfpMad { a: 0, b: 4, c: 2, dest: 0, mode: MAD_NONE });
        // v_if (the exponent field is 255), an infinity or a NaN: result *= x, which keeps an infinity and makes
        // a NaN of a NaN.
        tti!(PUSH_LANES);
        tti!(SfpIAdd { imm: MINUS_255, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(POP_LANES);
        tti!(SfpMov { src: 0, dest: 2, mode: MOV_NONE });
        tti!(POP_LANES);
        tti!(ALL_LANES);
        convert_to_bf16!(2, 0);
        push(dst_store(0, d));
    }
    set_prgm_float(LREG_PRGM0, LN2_BY_2_POW_23);
}
