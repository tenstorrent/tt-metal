// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Hyperbolic sine and cosine of a float tile (ckernel_sfpu_trigonometry.h: calculate_sinh and calculate_cosh, their
//! inits, and the helpers under them).
//!
//! Both start from an exponential of `|x|` held at a quarter of its value, which stays finite until the result
//! itself overflows: `i` is `|x| * log2(e)` rounded to an integer, the rest `f = |x| - i * ln(2)` goes through a
//! polynomial, and the power of two comes back as bits, `i` shifted to the exponent's place. An operation's init
//! programs the three constants that takes: `log2(e)`, `-ln(2)` and one coefficient of the polynomial.
//!
//! The C++ kernels are templates on the Dst width, so there are two builds of each. The one for a 32-bit Dst takes
//! `ln(2)` in two parts, a longer polynomial and a second Newton-Raphson step in the reciprocal; the one for a
//! 16-bit Dst rounds the result to BF16 before the store. The compiler allots sinh's LRegs differently in its two
//! builds, so sinh's parts are macros here that take the LRegs that differ, and each build names its own.
//!
//! No build has an SFPNOP: the compiler leaves no gap after an SFPMAD, SFPMUL or SFPADD in these kernels, also
//! where the next instruction reads the result.
use super::*;
use crate::llk::kernels::math_common;

/// What both inits program: `log2(e)`, and `-ln(2)`, whole for a 16-bit Dst. For a 32-bit one it is the high part,
/// and the kernel adds the low part's share itself.
const LOG2_E: u32 = 0x3fb8_aa3b; // 1.442695
const NEG_LN2: u32 = 0xbf31_7218; // -0.6931471805599453
const NEG_LN2_HI: u32 = 0xbf31_7200; // -0.693145752
const NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6

/// The polynomial of _sfpu_quarter_exp_abs_ for `exp(f)`, `1 + f * (C1 + f * (C2 + ..))`, for each Dst width. With a
/// 32-bit Dst `C1` is one. `C2` is the constant cosh_init programs.
const EXP_FP32_C6: u32 = 0x3ab4_a000; // 1.37805939e-3
const EXP_FP32_C5: u32 = 0x3c09_2f6e; // 8.37312452e-3
const EXP_FP32_C4: u32 = 0x3d2a_adad; // 4.16695364e-2
const EXP_FP32_C3: u32 = 0x3e2a_aa28; // 1.66664720e-1
const EXP_FP32_C2: u32 = 0x3eff_fffb; // 4.99999851e-1
const EXP_BF16_C4: u32 = 0x3d1f_3dad; // 0.038877178
const EXP_BF16_C3: u32 = 0x3e2c_3607; // 0.168174848
const EXP_BF16_C2: u32 = 0x3f00_07ff; // 0.500122011
const EXP_BF16_C1: u32 = 0x3f7f_fd9b; // 0.999963462

/// The polynomial of _sfpu_quarter_expm1_abs_ for `expm1(f)`, `f + f^2 * (C0 + f * (C1 + ..))`, for each Dst width.
/// `C1` is the constant sinh_init programs.
const EXPM1_FP32_C5: u32 = 0x394f_0000; // 1.974105835e-4
const EXPM1_FP32_C4: u32 = 0x3ab6_98f2; // 1.393107930e-3
const EXPM1_FP32_C3: u32 = 0x3c08_88fb; // 8.333439939e-3
const EXPM1_FP32_C2: u32 = 0x3d2a_aacf; // 4.166680202e-2
const EXPM1_FP32_C1: u32 = 0x3e2a_aaae; // 1.666667163e-1
const EXPM1_FP32_C0: u32 = 0x3eff_ffff; // 4.999999702e-1
const EXPM1_BF16_C3: u32 = 0x3c09_0000; // 8.361816406e-3
const EXPM1_BF16_C2: u32 = 0x3d2b_2000; // 4.177856445e-2
const EXPM1_BF16_C1: u32 = 0x3e2a_a000; // 1.666259766e-1
const EXPM1_BF16_C0: u32 = 0x3f00_0000; // 0.5

const ONE: u32 = 0x3f80_0000; // 1.0, the value of LREG_ONE
const QUARTER: u32 = 0x3e80_0000; // 0.25
const FOUR: u32 = 0x4080_0000; // 4.0

/// The BF16 immediates of SFPMULI and SFPADDI.
const INFINITY_BF16: u32 = 0x7f80;
const EIGHTH_BF16: u32 = 0x3e00; // 0.125
const NEG_QUARTER_BF16: u32 = 0xbe80; // -0.25

/// The bounds of the compares, negated, as SFPIADD's 12-bit immediate: `v < bound` is the lanes where `v - bound`
/// is negative, which is where an SFPIADD sets the lane flags.
const MINUS_23: u32 = (-23i32 as u32) & 0xfff;
const MINUS_24: u32 = (-24i32 as u32) & 0xfff;
const MINUS_130: u32 = (-130i32 as u32) & 0xfff;
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// `EXP_BF16_C1` less 1.0, both as integers, as SFPIADD's 12-bit immediate: -613, the coefficient being that many
/// floats below one.
const EXP_BF16_C1_FROM_ONE: u32 = EXP_BF16_C1.wrapping_sub(ONE) & 0xfff;

/// sfpi's `vInt << unsigned`: `dest` takes `src` shifted left by the immediate. The compiler sets the arithmetic
/// mode, which matters only to the right.
const SHIFT_BY_IMM: u32 = SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC;

/// Whether the FP32 bit pattern `bits` is exact as FP16: no more than ten mantissa bits, and an exponent FP16's
/// five bits hold, taken here as 1 to 30 on its bias. No constant of these kernels is near either end, so where the
/// compiler draws that line has not been seen.
const fn exact_as_fp16(bits: u32) -> bool {
    let exponent = (bits >> 23) & 0xff;
    bits & 0x1fff == 0 && exponent >= 113 && exponent <= 142
}

/// The FP16 pattern of an FP32 one that is `exact_as_fp16`: the sign, the exponent on FP16's bias (15 for FP32's
/// 127), and the ten mantissa bits.
const fn as_fp16(bits: u32) -> u32 {
    ((bits >> 16) & 0x8000) | ((((bits >> 23) & 0xff).wrapping_sub(112) & 0x1f) << 10) | ((bits >> 13) & 0x3ff)
}

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits` in every lane, from the code stream, in the form
/// sfpi loads a constant into a general LReg in: one SFPLOADI when the value is exact as BF16, one when it is exact
/// as FP16, else the low half and then the high half. (`load_float` for a value known at compile time, with the FP16
/// form that function leaves out and without the copy of a constant LReg.)
macro_rules! load_const {
    ($lreg:expr, $bits:expr) => {
        if $bits & 0xffff == 0 {
            tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Bf16, imm: $bits >> 16 });
        } else if exact_as_fp16($bits) {
            tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Fp16, imm: as_fp16($bits) });
        } else {
            tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
            tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
        }
    };
}

/// Programmable constant `$prgm` (`LREG_PRGM0` to `2`) takes the FP32 constant of bit pattern `$bits`, loaded as
/// `load_const!` loads it. LReg 0 is used on the way.
macro_rules! set_prgm_const {
    ($prgm:expr, $bits:expr) => {
        load_const!(0, $bits);
        tti!(SfpConfig { imm: 0, dest: $prgm, mode: CONFIG_FROM_LREG0 });
    };
}

/// LReg `lreg` rounded to BF16's precision, to the nearest value (sfpi's `convert<vFloat16b>` with
/// `RoundMode::Nearest`), for the store to a 16-bit Dst. The float conversions take no second operand: the compiler
/// fills `b` with LReg 9.
const fn nearest_bf16(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

/// LReg `lreg`, a float, to the integer nearest its magnitude, 255 at most (sfpi's `convert<vUInt8>` with
/// `RoundMode::Nearest`).
const fn nearest_uint8(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_UINT8 }
}

/// The row counters to zero, and the constants of calculate_cosh: `log2(e)`, `-ln(2)` and the polynomial's `C2`
/// (cosh_init). Follows the frame's `init`.
pub fn cosh_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    set_prgm_const!(LREG_PRGM0, LOG2_E);
    if is_fp32_dest_acc_en {
        set_prgm_const!(LREG_PRGM1, NEG_LN2_HI);
        set_prgm_const!(LREG_PRGM2, EXP_FP32_C2);
    } else {
        set_prgm_const!(LREG_PRGM1, NEG_LN2);
        set_prgm_const!(LREG_PRGM2, EXP_BF16_C2);
    }
}

/// The row counters to zero, and the constants of calculate_sinh: `log2(e)`, `-ln(2)` and the polynomial's `C1`
/// (sinh_init). Follows the frame's `init`.
pub fn sinh_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    set_prgm_const!(LREG_PRGM0, LOG2_E);
    if is_fp32_dest_acc_en {
        set_prgm_const!(LREG_PRGM1, NEG_LN2_HI);
        set_prgm_const!(LREG_PRGM2, EXPM1_FP32_C1);
    } else {
        set_prgm_const!(LREG_PRGM1, NEG_LN2);
        set_prgm_const!(LREG_PRGM2, EXPM1_BF16_C1);
    }
}

/// LReg `$y` takes `1 / x` of the positive `x` in LReg `$x` (_sfpu_reciprocal_gt0_): SFPARECIP's estimate, then one
/// Newton-Raphson step, `y += y * (1 - x * y)`, or two for a 32-bit Dst. The error term `1 - x * y` of the last step
/// goes to LReg `$e_last` and that of the step before it to LReg `$e`: where the caller has no further use of `x`,
/// the compiler gives the last one `x`'s own LReg.
macro_rules! reciprocal_gt0 {
    ($fp32:expr, x: $x:expr, y: $y:expr, e: $e:expr, e_last: $e_last:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        if $fp32 {
            tti!(SfpMad { a: $x, b: $y, c: LREG_ONE, dest: $e, mode: MAD_NEGATE_A });
            tti!(SfpMad { a: $y, b: $e, c: $y, dest: $y, mode: MAD_NONE });
        }
        tti!(SfpMad { a: $x, b: $y, c: LREG_ONE, dest: $e_last, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: $y, b: $e_last, c: $y, dest: $y, mode: MAD_NONE });
    };
}

/// LReg 0 goes from `x` to `exp(|x|) / 4` (_sfpu_quarter_exp_abs_): infinity where that overflows, and a NaN stays
/// one. LReg 1 to 4 are used on the way.
#[inline(always)]
fn quarter_exp_abs(is_fp32_dest_acc_en: bool) {
    // j = x * log2(e)
    tti!(SfpMul { a: 0, b: LREG_PRGM0, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
    // a = |x|, over x.
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
    // i = |j| rounded, in LReg 3, and j = i as a float, in LReg 2.
    tti!(nearest_uint8(3));
    tti!(SfpCast { src: 3, dest: 2, mode: SFPCAST_SM32_TO_FP32_RNE });
    // f = a - j * ln(2), then r = exp(f) by Horner's rule up to its last step, in LReg 1. The steps are f in
    // LReg 2 times r, plus a coefficient that LReg 4 takes for the step.
    if is_fp32_dest_acc_en {
        // The high part of ln(2), then the low part.
        tti!(SfpMad { a: 2, b: LREG_PRGM1, c: 0, dest: 4, mode: MAD_NONE });
        load_const!(1, NEG_LN2_LO);
        tti!(SfpMad { a: 2, b: 1, c: 4, dest: 2, mode: MAD_NONE });
        load_const!(1, EXP_FP32_C6);
        load_const!(4, EXP_FP32_C5);
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        load_const!(4, EXP_FP32_C4);
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        load_const!(4, EXP_FP32_C3);
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_PRGM2, dest: 1, mode: MAD_NONE });
        // i += 125: the exponent's bias of 127, less 2 for the quarter.
        tti!(SfpIAdd { imm: 125, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    } else {
        tti!(SfpMad { a: 2, b: LREG_PRGM1, c: 0, dest: 2, mode: MAD_NONE });
        load_const!(1, EXP_BF16_C4);
        load_const!(4, EXP_BF16_C3);
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        // i += 125: the exponent's bias of 127, less 2 for the quarter.
        tti!(SfpIAdd { imm: 125, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_PRGM2, dest: 1, mode: MAD_NONE });
        // C1 is 613 floats below 1.0, and the compiler makes it from the constant LReg with one integer add rather
        // than load it with two instructions.
        tti!(SfpIAdd { imm: EXP_BF16_C1_FROM_ONE, src: LREG_ONE, dest: 4, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
    }
    // y = a * infinity: the result where i is too large, and a NaN's.
    tti!(SfpMulI { imm: INFINITY_BF16, dest: 0, mode: MAD_NONE });
    // The polynomial's last step: r = r * f + 1.
    tti!(SfpMad { a: 1, b: 2, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    // Where i < 255 (the difference goes to LReg 2, f being done with): y = r * 2^(i - 127), the power of two as
    // i shifted to the exponent's place.
    tti!(SfpIAdd { imm: MINUS_255, src: 3, dest: 2, mode: IADD_IMM });
    tti!(SfpShft { imm: 23, src: 3, dest: 3, mode: SHIFT_BY_IMM });
    tti!(SfpMul { a: 1, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
}

/// `iterations` vectors to their hyperbolic cosine (calculate_cosh): with `q = exp(|x|) / 4`, `cosh(x)` is
/// `2 * q + (1 / q) / 8`, and `2 * q` alone where the second term is too small to count. A 16-bit Dst takes the
/// result rounded to BF16.
pub fn calculate_cosh(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // q, over x in LReg 0, and r = 1 / q in LReg 1.
        quarter_exp_abs(is_fp32_dest_acc_en);
        reciprocal_gt0!(is_fp32_dest_acc_en, x: 0, y: 1, e: 2, e_last: 2);
        // y = q + q (an SFPADD is 1.0 * b + c).
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: 0, dest: 2, mode: MAD_NONE });
        // r *= 0.125
        tti!(SfpMulI { imm: EIGHTH_BF16, dest: 1, mode: MAD_NONE });
        // q's exponent, over q, and where it is below 24: y += r.
        tti!(SfpExExp { imm: 0, src: 0, dest: 0, mode: SFPEXEXP_DEBIAS });
        tti!(SfpIAdd { imm: MINUS_24, src: 0, dest: 0, mode: IADD_IMM });
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: 1, dest: 2, mode: MAD_NONE });
        tti!(ALL_LANES);
        if !is_fp32_dest_acc_en {
            tti!(nearest_bf16(2));
        }
        tti!(dst_store(2, 0));
        tti!(NEXT_VECTOR);
    }
}

/// LReg `$a` takes `expm1(|x|) / 4` of the `x` in LReg `$x` (_sfpu_quarter_expm1_abs_): infinity where that
/// overflows, and a NaN stays one. The polynomial is evaluated in LReg `$r`, and LReg 3 to 6 are used on the way.
macro_rules! quarter_expm1_abs {
    ($fp32:expr, x: $x:expr, a: $a:expr, r: $r:expr) => {
        // j = x * log2(e)
        tti!(SfpMul { a: $x, b: LREG_PRGM0, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        // a = |x|
        tti!(SfpSetSgn { imm: 0, src: $x, dest: $a, mode: SETSGN_IMM });
        // i = |j| rounded, in LReg 3, and j = i as a float, in LReg 4.
        tti!(nearest_uint8(3));
        tti!(SfpCast { src: 3, dest: 4, mode: SFPCAST_SM32_TO_FP32_RNE });
        // f = a - j * ln(2), into LReg 4, then r = (expm1(f) - f) / f^2 by Horner's rule: the steps are f times r,
        // plus a coefficient that LReg 5 or 6 takes for the step. s = f * f goes to LReg 5 between two of them.
        if $fp32 {
            // The high part of ln(2), then the low part, which the polynomial's LReg holds until it is needed.
            tti!(SfpMad { a: 4, b: LREG_PRGM1, c: $a, dest: 5, mode: MAD_NONE });
            load_const!($r, NEG_LN2_LO);
            tti!(SfpMad { a: 4, b: $r, c: 5, dest: 4, mode: MAD_NONE });
            load_const!($r, EXPM1_FP32_C5);
            load_const!(5, EXPM1_FP32_C4);
            tti!(SfpMad { a: $r, b: 4, c: 5, dest: $r, mode: MAD_NONE });
            load_const!(5, EXPM1_FP32_C3);
            tti!(SfpMad { a: $r, b: 4, c: 5, dest: $r, mode: MAD_NONE });
            load_const!(5, EXPM1_FP32_C2);
            tti!(SfpMad { a: $r, b: 4, c: 5, dest: $r, mode: MAD_NONE });
            tti!(SfpMul { a: 4, b: 4, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
            tti!(SfpMad { a: $r, b: 4, c: LREG_PRGM2, dest: $r, mode: MAD_NONE });
            load_const!(6, EXPM1_FP32_C0);
            tti!(SfpMad { a: $r, b: 4, c: 6, dest: $r, mode: MAD_NONE });
        } else {
            tti!(SfpMad { a: 4, b: LREG_PRGM1, c: $a, dest: 4, mode: MAD_NONE });
            load_const!($r, EXPM1_BF16_C3);
            load_const!(5, EXPM1_BF16_C2);
            tti!(SfpMad { a: $r, b: 4, c: 5, dest: $r, mode: MAD_NONE });
            tti!(SfpMul { a: 4, b: 4, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
            tti!(SfpMad { a: $r, b: 4, c: LREG_PRGM2, dest: $r, mode: MAD_NONE });
            load_const!(6, EXPM1_BF16_C0);
            tti!(SfpMad { a: $r, b: 4, c: 6, dest: $r, mode: MAD_NONE });
        }
        // w = 0.25
        load_const!(6, QUARTER);
        // r = r * s + f: expm1(f).
        tti!(SfpMad { a: $r, b: 5, c: 4, dest: $r, mode: MAD_NONE });
        // scale = 2^i / 4, over f: i shifted to the exponent's place, plus the bits of w as an integer.
        tti!(SfpShft { imm: 23, src: 3, dest: 4, mode: SHIFT_BY_IMM });
        tti!(SfpIAdd { imm: 0, src: 6, dest: 4, mode: IADD_CC_NONE });
        // bias = scale - w, over s.
        tti!(SfpMov { src: 4, dest: 5, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: NEG_QUARTER_BF16, dest: 5, mode: MAD_NONE });
        // y = a * infinity, over a: the result where i is too large, and a NaN's.
        tti!(SfpMulI { imm: INFINITY_BF16, dest: $a, mode: MAD_NONE });
        // Where i < 130: y = r * scale + bias.
        tti!(SfpIAdd { imm: MINUS_130, src: 3, dest: 3, mode: IADD_IMM });
        tti!(SfpMad { a: $r, b: 4, c: 5, dest: $a, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

/// LReg `$result` takes `sinh(x)` of the `x` in LReg `$x` (_sfpu_sinh_): with `q = expm1(|x|) / 4` and
/// `r = 1 / (4 * q + 1)`, `sinh(|x|)` is `2 * q * (1 + r)`; `2 * q` alone where `q` is 2^23 or more, and `x` itself
/// where `q` is below 2^-27. LReg `$q` takes `q` and LReg `$poly` its polynomial, then LReg `$y` the value for
/// `|x|` and LReg `$recip` the `r`; LReg 3 to 6 are used on the way.
macro_rules! sinh {
    ($fp32:expr, x: $x:expr, q: $q:expr, poly: $poly:expr, y: $y:expr, recip: $recip:expr, result: $result:expr) => {
        quarter_expm1_abs!($fp32, x: $x, a: $q, r: $poly);
        // e = 4 * q + 1: exp(|x|). The four, then e, are in the LReg y takes later.
        load_const!($y, FOUR);
        tti!(SfpMad { a: $q, b: $y, c: LREG_ONE, dest: $y, mode: MAD_NONE });
        // r = 1 / e. The last error term goes over e.
        reciprocal_gt0!($fp32, x: $y, y: $recip, e: 4, e_last: $y);
        // q's exponent.
        tti!(SfpExExp { imm: 0, src: $q, dest: 4, mode: SFPEXEXP_DEBIAS });
        // The lanes where it is -27 or more: the sum of the compare goes to y's LReg, which only then takes the
        // value of the other lanes, x, in a copy to all lanes whatever their flags.
        tti!(SfpIAdd { imm: 27, src: 4, dest: $y, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpMov { src: $x, dest: $y, mode: MOV_ALL_LANES });
        // In those lanes y = q + q (an SFPADD is 1.0 * b + c), and where the exponent is also below 23,
        // y = y * r + y.
        tti!(SfpAdd { a: LREG_ONE, b: $q, c: $q, dest: $y, mode: MAD_NONE });
        tti!(SfpIAdd { imm: MINUS_23, src: 4, dest: 4, mode: IADD_IMM });
        tti!(SfpMad { a: $y, b: $recip, c: $y, dest: $y, mode: MAD_NONE });
        tti!(ALL_LANES);
        // copysgn(y, x): an SFPSETSGN gives y the sign its destination has, so the result's LReg holds x first: it
        // is x's own LReg, or takes a copy.
        if $result != $x {
            tti!(SfpMov { src: $x, dest: $result, mode: MOV_ALL_LANES });
        }
        tti!(SfpSetSgn { imm: 0, src: $y, dest: $result, mode: SETSGN_FROM_DEST });
    };
}

/// `iterations` vectors to their hyperbolic sine (calculate_sinh). A 16-bit Dst takes the result rounded to BF16.
pub fn calculate_sinh(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        tti!(dst_load(2, 0));
        // The LRegs as the compiler allots them in each build of the C++ kernel.
        if is_fp32_dest_acc_en {
            sinh!(true, x: 2, q: 1, poly: 0, y: 3, recip: 0, result: 2);
            tti!(dst_store(2, 0));
        } else {
            sinh!(false, x: 2, q: 0, poly: 1, y: 1, recip: 3, result: 0);
            tti!(nearest_bf16(0));
            tti!(dst_store(0, 0));
        }
        tti!(NEXT_VECTOR);
    }
}
