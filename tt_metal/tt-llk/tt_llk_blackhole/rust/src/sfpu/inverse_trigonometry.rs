// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The inverse trigonometric functions of a float tile: atan, asin and acos (ckernel_sfpu_trigonometry.h, and for
//! the whole-tile BF16 acos ckernel_sfpu_acos_bf16.h with the ckernel_sfpu_acos_bf16_*.h it includes).
//!
//! Each has a form for a 32-bit Dst and a form for a 16-bit Dst, which is fitted to fewer bits and rounds its result
//! to BF16 before the store. The functions below are the C++ ones under their names. Each says which LRegs hold its
//! argument and its result: the ones the compiled C++ kernel has there. A function the compiler placed twice, with
//! different LRegs, is a macro that takes them.
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

// What the kernels share ----------------------------------------------------------------------------------------------

/// pi/2 (PI_2), pi, and the two constants the compiler builds others from, as FP32 bit patterns.
const PI_2: u32 = 0x3fc9_0fdb; // 1.5707964
const PI: u32 = 0x4049_0fdb; // 3.1415927
const ONE_BITS: u32 = 0x3f80_0000; // 1.0: what LReg 10 holds
const TWO_BITS: u32 = 0x4000_0000; // 2.0

/// Values exact as BF16, as the 16 bits an SFPLOADI, SFPMULI or SFPADDI takes.
const HALF: u32 = 0x3f00; // 0.5
const NEG_HALF: u32 = 0xbf00; // -0.5
const ONE_AND_HALF: u32 = 0x3fc0; // 1.5
const TWO: u32 = 0x4000; // 2.0
const NEG_TWO: u32 = 0xc000; // -2.0
const NEG_ZERO: u32 = 0x8000; // -0.0
const QUIET_NAN: u32 = 0x7fc0; // std::numeric_limits<float>::quiet_NaN()

/// The exponent field of an infinity or a NaN.
const EXPONENT_MAX: i32 = 255;

/// A signed value as the 12-bit immediate of SFPIADD and SFPSHFT.
const fn imm12(value: i32) -> u32 {
    (value as u32) & 0xfff
}

/// sfpi's `vUInt >> 1`: `dest` takes `src` shifted right by one bit, zero filling in.
const fn shift_right_1(src: u32, dest: u32) -> SfpShft {
    SfpShft { imm: imm12(-1), src, dest, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC }
}

/// LReg `dest` takes LReg `src` rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with
/// `RoundMode::Nearest`), ahead of the store to a 16-bit Dst. The conversions to a float read no second operand; the
/// compiler names LReg 9 there.
const fn to_bf16_nearest(src: u32, dest: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src, dest, mode: STOCH_FP32_TO_BF16 }
}

/// A `v_if` inside another: the lane flags are saved before its compare (SFPPUSHC) and taken back at its `v_endif`
/// (SFPPOPC).
const PUSH_FLAGS: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH };
const POP_FLAGS: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP };

/// `v_else`: the lanes the `v_if` before it left out (SFPCOMPC).
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits` the way sfpi loads one that is exact neither as BF16
/// nor as FP16: the low half, then the high half. An integer of more than 16 bits is loaded the same way.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

// Copies of other headers' functions ----------------------------------------------------------------------------------
//
// The kernels here call into ckernel_sfpu_recip.h, ckernel_sfpu_sqrt.h and ckernel_sfpu_sqrt_custom.h. What they need
// of those is copied here, each with the LRegs its one caller has; when those headers have ports of their own these
// belong there.

/// The seed of the 23-bit square root's reciprocal root and the two coefficients of its refinement
/// (sqrt_23_bit_seed, sqrt_23_bit_c1 and sqrt_23_bit_c2 of ckernel_sfpu_sqrt.h).
const SQRT_23_BIT_SEED: u32 = 0x5f11_10a0;
const SQRT_23_BIT_C1: u32 = 0x4012_14c9; // 2.2825186
const SQRT_23_BIT_C2: u32 = 0x4010_3626; // 2.2533049

/// A copy of sqrt_init with `APPROXIMATION_MODE` false (ckernel_sfpu_sqrt.h): the row counters to zero, and the
/// 23-bit square root's seed (an integer) and coefficients in the programmable constants.
fn sqrt_init() {
    math_common::reset_counters();
    load_fp32!(0, SQRT_23_BIT_SEED);
    tti!(SfpConfig { imm: 0, dest: LREG_PRGM0, mode: CONFIG_FROM_LREG0 });
    set_prgm_float(LREG_PRGM1, SQRT_23_BIT_C1);
    set_prgm_float(LREG_PRGM2, SQRT_23_BIT_C2);
}

/// A copy of sfpu_reciprocal_init with `APPROXIMATE` false (ckernel_sfpu_recip.h): the 2.0 of `reciprocal`'s
/// Newton-Raphson steps in programmable constant 0.
fn reciprocal_init() {
    set_prgm_float(LREG_PRGM0, TWO_BITS);
}

/// LReg 0 takes the reciprocal of LReg 1, in the lanes enabled: a copy of sfpu_reciprocal with `APPROXIMATE` false
/// (ckernel_sfpu_recip.h: sfpu_reciprocal_iter with two iterations, not normalized). The approximate reciprocal
/// y, then y = y * (2 - x * y) twice, the second time only where the first's t = x * y - 2 is negative: where x is
/// zero or infinite t is NaN, which is not. It runs inside the caller's `v_if`. LReg 4, 6 and 7 are used on the way.
#[inline(always)]
fn reciprocal() {
    tti!(SfpARecip { src: 1, dest: 0, mode: RecipMode::Recip });
    // t = x * y - 2.
    tti!(SfpMad { a: 1, b: 0, c: LREG_PRGM0, dest: 6, mode: MAD_NEGATE_C });
    // y1 = y * -t - 0: the product negated, and a -0 loaded for it to be added to.
    tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: 6, b: 0, c: 4, dest: 4, mode: MAD_NEGATE_A });
    tti!(PUSH_FLAGS);
    tti!(SfpGt { imm: 0, src: 6, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // The second t comes out negated, 2 - x * y1, which is what the last multiply takes.
    tti!(SfpMad { a: 1, b: 4, c: LREG_PRGM0, dest: 6, mode: MAD_NEGATE_A });
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: 4, b: 6, c: 7, dest: 0, mode: MAD_NONE });
    tti!(POP_FLAGS);
}

/// The seed of sfpu_sqrt_custom's reciprocal root, a BF16 immediate: the bit pattern 0x5f37_0000.
const SQRT_CUSTOM_MAGIC: u32 = 0x5f37;

/// One Newton-Raphson step of sfpu_sqrt_custom: LReg 1 takes `(approx * approx * neg_half_val + 1.5) * approx`,
/// with `approx` in LReg `$approx`, `neg_half_val` in LReg 7, and LReg `$product` used on the way.
macro_rules! sqrt_custom_step {
    ($approx:expr, $product:expr) => {
        tti!(SfpMul { a: $approx, b: $approx, c: LREG_ZERO, dest: $product, mode: MAD_NONE });
        tti!(SfpMul { a: $product, b: 7, c: LREG_ZERO, dest: $product, mode: MAD_NONE });
        tti!(SfpAddI { imm: ONE_AND_HALF, dest: $product, mode: MAD_NONE });
        tti!(SfpMul { a: $product, b: $approx, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    };
}

/// LReg 0 to its square root, in the lanes enabled: a copy of sfpu_sqrt_custom (ckernel_sfpu_sqrt_custom.h, with
/// two Newton-Raphson iterations and `NEGATIVE_INFINITY_SAFE` false). The fast inverse square root, refined twice
/// and multiplied by the value; a zero, an infinity or a NaN passes through. It runs inside the caller's `v_if`.
/// LReg 1, 6 and 7 are used on the way.
#[inline(always)]
fn sqrt_custom() {
    // The lanes where val is not zero and is finite: its exponent field is below 255.
    tti!(PUSH_FLAGS);
    tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
    tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: imm12(-EXPONENT_MAX), src: 1, dest: 1, mode: IADD_IMM });
    // approx = magic - (val's bits >> 1).
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: SQRT_CUSTOM_MAGIC });
    tti!(shift_right_1(0, 6));
    tti!(SfpIAdd { imm: 0, src: 1, dest: 6, mode: IADD_SUB | IADD_CC_NONE });
    // neg_half_val = val * -0.5.
    tti!(SfpMov { src: 0, dest: 7, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: NEG_HALF, dest: 7, mode: MAD_NONE });
    // The first step leaves approx in LReg 1, where the second takes it from.
    sqrt_custom_step!(6, 1);
    sqrt_custom_step!(1, 6);
    // out = approx * val.
    tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(POP_FLAGS);
}

// atan ----------------------------------------------------------------------------------------------------------------

/// The polynomial of the 32-bit form, in s = a * a: atan(a) = a + a * s * (C0 + C1 * s + .. + C7 * s^7) on [0, 1].
/// C7 to C2 are exact as FP16 or as BF16 and are given as the 16 bits loaded; C1 and C0 are FP32 bit patterns, kept
/// in programmable constants 1 and 2.
const ATAN_C7: u32 = 0x1c07; // 0x1.01cp-8, FP16
const ATAN_C6: u32 = 0xa52f; // -0x1.4bcp-6, FP16
const ATAN_C5: u32 = 0x2a4c; // 0x1.93p-5, FP16
const ATAN_C4: u32 = 0xad23; // -0x1.48cp-4, FP16
const ATAN_C3: u32 = 0x2ef5; // 0x1.bd4p-4, FP16
const ATAN_C2: u32 = 0xbe12; // -0x1.24p-3, BF16
const ATAN_C1: u32 = 0x3e4c_c9c2; // 0x1.999384p-3
const ATAN_C0: u32 = 0xbeaa_aaa9; // -0x1.555552p-2

/// The polynomial of the 16-bit form, in t1 = t0 * t0: atan(t0) = t0 * (C0 + C1 * t1 + C2 * t1^2 + C3 * t1^3).
const ATAN_BF16_C0: u32 = 0x3f7f_f219; // 0.99978787
const ATAN_BF16_C1: u32 = 0xbea6_d062; // -0.32580858
const ATAN_BF16_C2: u32 = 0x3e1f_501a; // 0.155579
const ATAN_BF16_C3: u32 = 0xbd35_8ff6; // -0.044326745

/// |x| from 2^26 on has pi/2 as its arctangent, to FP32's precision.
const ATAN_NO_RECIPROCAL_EXPONENT: i32 = 26;

/// The row counters to zero, and the constants of the form the Dst format selects (atan_init): the last two
/// coefficients of the 32-bit form's polynomial, or the 2.0 of the 16-bit form's reciprocal. Follows the frame's
/// `init`.
pub fn atan_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM1, ATAN_C1);
        set_prgm_float(LREG_PRGM2, ATAN_C0);
    } else {
        reciprocal_init();
    }
}

/// LReg 3 takes the reciprocal of LReg 0, a positive value, in the lanes enabled (_sfpu_reciprocal_gt0_ with
/// `is_fp32_dest_acc_en`): the approximate reciprocal y, then y += y * (1 - x * y) twice. LReg 4 and 5 are used on
/// the way, and the second step's error term replaces the argument in LReg 0.
#[inline(always)]
fn reciprocal_gt0() {
    tti!(SfpARecip { src: 0, dest: 4, mode: RecipMode::Recip });
    tti!(SfpMad { a: 0, b: 4, c: LREG_ONE, dest: 5, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: 4, b: 5, c: 4, dest: 4, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_ONE, dest: 0, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: 4, b: 0, c: 4, dest: 3, mode: MAD_NONE });
}

/// LReg 1 to its arctangent, for a 32-bit Dst (sfpu_atan_fp32): a polynomial in `a`, which is |x| below one and
/// 1 / |x| from one on, where the result is pi/2 less the polynomial. LReg 0 and 2 to 5 are used on the way.
#[inline(always)]
fn atan_fp32() {
    // ax = |x|, and e, its exponent: the lanes with e >= 0, where |x| >= 1, stay enabled.
    tti!(SfpSetSgn { imm: 0, src: 1, dest: 0, mode: SETSGN_IMM });
    tti!(SfpExExp { imm: 0, src: 0, dest: 2, mode: SFPEXEXP_DEBIAS | SFPEXEXP_CC_SGN | SFPEXEXP_CC_COMP });
    // a = ax, copied in every lane whatever its flag; then, in those lanes, a = (ax's bits - 1) * 0: zero, for the
    // pi/2 asymptote, and NaN for a NaN.
    tti!(SfpIAdd { imm: imm12(-1), src: 0, dest: 4, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpMov { src: 0, dest: 3, mode: MOV_ALL_LANES });
    tti!(SfpMul { a: 4, b: LREG_ZERO, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
    // Of those lanes, the ones with e < 26 take a = 1 / ax: the inner `v_if` narrows the flags, and one SFPENCC ends
    // both.
    tti!(SfpIAdd { imm: imm12(-ATAN_NO_RECIPROCAL_EXPONENT), src: 2, dest: 4, mode: IADD_IMM });
    reciprocal_gt0();
    tti!(ALL_LANES);
    // p, from the top coefficient down, and s = a * a.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: ATAN_C7 });
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ATAN_C6 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ATAN_C5 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ATAN_C4 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ATAN_C3 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: ATAN_C2 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    // a3 = s * a, then the two coefficients the init programmed.
    tti!(SfpMul { a: 4, b: 3, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    load_fp32!(4, PI_2);
    // r = p * a3 + a.
    tti!(SfpMad { a: 0, b: 5, c: 3, dest: 0, mode: MAD_NONE });
    // Where e >= 0, r = pi/2 - r.
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_GTE0 });
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: 4, dest: 0, mode: MAD_NEGATE_A });
    tti!(ALL_LANES);
    // x's sign on the result.
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_FROM_DEST });
}

/// LReg 1 takes the arctangent of LReg 3, for a 16-bit Dst (sfpu_atan_bf16): NaN for a NaN, else a polynomial in
/// t0, which is |val| below one and 1 / |val| from one on, where the result is pi/2 less the polynomial. LReg 0, 2
/// and 4 to 7 are used on the way.
#[inline(always)]
fn atan_bf16() {
    // t0 = |val|.
    tti!(SfpAbs { imm: 0, src: 3, dest: 1, mode: SFPABS_FLOAT });
    // The lanes where val is a NaN: its exponent field is 255 and its mantissa is not zero.
    tti!(SfpExExp { imm: 0, src: 3, dest: 0, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: imm12(-EXPONENT_MAX), src: 0, dest: 0, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpExMan { imm: 0, src: 3, dest: 0, mode: SFPEXMAN_PAD9 });
    tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
    // result = 0 in every lane, then NaN in those.
    tti!(SfpMov { src: LREG_ZERO, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(OTHER_LANES);
    // absval_minus_1 = t0 - 1; where it is not negative, t0 = 1 / t0.
    tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_NEG_ONE, dest: 5, mode: MAD_NONE });
    tti!(PUSH_FLAGS);
    tti!(SfpLe { imm: 0, src: 5, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    reciprocal();
    tti!(SfpMov { src: 0, dest: 1, mode: MOV_NONE });
    tti!(POP_FLAGS);
    // t1 = t0 * t0, and the polynomial in it from the top coefficient down.
    tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    load_fp32!(4, ATAN_BF16_C3);
    load_fp32!(6, ATAN_BF16_C2);
    tti!(SfpMad { a: 0, b: 4, c: 6, dest: 4, mode: MAD_NONE });
    load_fp32!(6, ATAN_BF16_C1);
    tti!(SfpMad { a: 0, b: 4, c: 6, dest: 4, mode: MAD_NONE });
    load_fp32!(6, ATAN_BF16_C0);
    tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
    // t1 = t1 * t0.
    tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    // Where absval_minus_1 is not negative, t1 = pi/2 - t1.
    tti!(PUSH_FLAGS);
    tti!(SfpLe { imm: 0, src: 5, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    load_fp32!(1, PI_2);
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: 1, dest: 0, mode: MAD_NEGATE_A });
    tti!(POP_FLAGS);
    // The result moves to LReg 1 in every lane, and the lanes that are not NaN take t1 with val's sign there.
    tti!(SfpMov { src: 2, dest: 1, mode: MOV_ALL_LANES });
    tti!(SfpMov { src: 3, dest: 1, mode: MOV_NONE });
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_FROM_DEST });
    tti!(ALL_LANES);
}

/// `iterations` vectors to their arctangent (calculate_atan).
pub fn calculate_atan(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            tti!(dst_load(1, 0));
            atan_fp32();
            tti!(dst_store(1, 0));
        } else {
            tti!(dst_load(3, 0));
            atan_bf16();
            tti!(to_bf16_nearest(1, 0));
            tti!(dst_store(0, 0));
        }
        tti!(NEXT_VECTOR);
    }
}

// asin and acos -------------------------------------------------------------------------------------------------------

/// Where the forms change to the reduced argument sqrt((1 - |x|) / 2): from |x| = 0.5625 on in the 32-bit ones
/// (`cutoff`), from 0.625 on in the 16-bit one. Each is given negated, as the BF16 immediate an SFPADDI adds.
const NEG_CUTOFF: u32 = 0xbf10; // -0.5625
const NEG_CUTOFF_BF16: u32 = 0xbf20; // -0.625

/// The polynomial of asin's 32-bit form, in s = z * z: asin(z) = z + z * s * (C1 + C2 * s + .. + C5 * s^4) on
/// [0, 0.5625]. C5 to C3 are given as the 16 bits loaded, C2 and C1 as FP32 bit patterns.
const ASIN_C5: u32 = 0x3d4f; // 0x1.9ep-5, BF16
const ASIN_C4: u32 = 0x24d9; // 0x1.364p-6, FP16
const ASIN_C3: u32 = 0x29f7; // 0x1.7dcp-5, FP16
const ASIN_C2: u32 = 0x3d99_4d3a; // 0x1.329a74p-4
const ASIN_C1: u32 = 0x3e2a_abc6; // 0x1.55578cp-3

/// The same for acos's 32-bit form, one degree higher.
const ACOS_C6: u32 = 0x2a0c; // 0x1.83p-5, FP16
const ACOS_C5: u32 = 0x3be5; // 0x1.cap-8, BF16
const ACOS_C4: u32 = 0x2856; // 0x1.158p-5, FP16
const ACOS_C3: u32 = 0x29ab; // 0x1.6acp-5, FP16
const ACOS_C2: u32 = 0x3d99_a08f; // 0x1.33411ep-4
const ACOS_C1: u32 = 0x3e2a_aaa9; // 0x1.555552p-3

/// The polynomial of the 16-bit form, in z2 = z * z: asin(z) = z * (C0 + C1 * z2 + C2 * z2^2 + C3 * z2^3) for
/// |z| <= 0.625.
const ASIN_BF16_C0: u32 = 0x3f7f_fe99; // 0.9999786
const ASIN_BF16_C1: u32 = 0x3e2b_bcc3; // 0.16771226
const ASIN_BF16_C2: u32 = 0x3d82_b032; // 0.06381263
const ASIN_BF16_C3: u32 = 0x3daa_49f1; // 0.083148845

/// With a 32-bit Dst, the constants of the endpoint square root (asin_acos_init); the 16-bit forms need none.
fn asin_acos_init(is_fp32_dest_acc_en: bool) {
    if is_fp32_dest_acc_en {
        sqrt_init();
    }
}

/// The row counters to zero, and what the Dst format's form needs (asin_init). Follows the frame's `init_once`.
pub fn asin_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    asin_acos_init(is_fp32_dest_acc_en);
}

/// The same for acos (acos_init).
pub fn acos_init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    asin_acos_init(is_fp32_dest_acc_en);
}

/// LReg `$y` takes the square root of LReg `$x`, which is not negative on the functions' domain
/// (_sfpu_sqrt_endpoint_): the 23-bit square root of ckernel_sfpu_sqrt.h without its special cases, on the seed and
/// coefficients `sqrt_init` programmed. A zero gives zero. LReg 5 and 6 are used on the way.
macro_rules! sqrt_endpoint {
    ($x:expr, $y:expr) => {
        // y = seed - (x's bits >> 1), an estimate of 1 / sqrt(x).
        tti!(shift_right_1($x, $y));
        tti!(SfpIAdd { imm: 0, src: LREG_PRGM0, dest: $y, mode: IADD_SUB | IADD_CC_NONE });
        // xy = x * y; c = -y * xy; y = y * (c1 + c * (c2 + c)).
        tti!(SfpMul { a: $x, b: $y, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
        tti!(SfpMul { a: $y, b: 5, c: LREG_ZERO, dest: 5, mode: MAD_NEGATE_A });
        tti!(SfpAdd { a: LREG_ONE, b: LREG_PRGM2, c: 5, dest: 6, mode: MAD_NONE });
        tti!(SfpMad { a: 5, b: 6, c: LREG_PRGM1, dest: 5, mode: MAD_NONE });
        tti!(SfpMul { a: $y, b: 5, c: LREG_ZERO, dest: $y, mode: MAD_NONE });
        // xy = x * y, now close to the root; e = 1 - y * xy; the root is e * (0.5 * xy) + xy.
        tti!(SfpMul { a: $x, b: $y, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
        tti!(SfpMad { a: $y, b: 5, c: LREG_ONE, dest: $y, mode: MAD_NEGATE_A });
        tti!(SfpMov { src: 5, dest: 6, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: HALF, dest: 6, mode: MAD_NONE });
        tti!(SfpMad { a: $y, b: 6, c: 5, dest: $y, mode: MAD_NONE });
    };
}

/// LReg 2 to its arcsine, for a 32-bit Dst (sfpu_asin_fp32): a polynomial in z, which is |x| below 0.5625 and
/// sqrt((1 - |x|) / 2) from there on, where asin(|x|) = pi/2 - 2 * asin(z). NaN outside [-1, 1]. LReg 0, 1 and 3
/// to 6 are used on the way.
#[inline(always)]
fn asin_fp32() {
    // ax = |x|; half_d = (1 - ax) * 0.5; t = ax - 0.5625.
    tti!(SfpAbs { imm: 0, src: 2, dest: 1, mode: SFPABS_FLOAT });
    tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_ONE, dest: 3, mode: MAD_NEGATE_A });
    tti!(SfpMulI { imm: HALF, dest: 3, mode: MAD_NONE });
    tti!(SfpMov { src: 1, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_CUTOFF, dest: 4, mode: MAD_NONE });
    // z = sqrt(half_d), but ax where t < 0.
    sqrt_endpoint!(3, 0);
    tti!(SfpGt { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
    // s = z * z, and p from the top coefficient down.
    tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: ASIN_C5 });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: ASIN_C4 });
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: ASIN_C3 });
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, ASIN_C2);
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, ASIN_C1);
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
    // p *= s; r = p * z + z.
    tti!(SfpMul { a: 1, b: 5, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    load_fp32!(5, PI_2);
    tti!(SfpMad { a: 1, b: 0, c: 0, dest: 0, mode: MAD_NONE });
    // Where t >= 0, r = pi/2 + -2 * r: the compiler multiplies a copy of r by the -2 as an immediate.
    tti!(SfpLe { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 0, dest: 1, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: NEG_TWO, dest: 1, mode: MAD_NONE });
    tti!(SfpAdd { a: LREG_ONE, b: 5, c: 1, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
    // x's sign on the result.
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_FROM_DEST });
    // NaN where |x| > 1: half_d is negative there.
    tti!(SfpGt { imm: 0, src: 3, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(ALL_LANES);
}

/// LReg 0 takes the arccosine of LReg 4, for a 32-bit Dst (sfpu_acos_fp32): asin's reduction and a polynomial of
/// its shape, with the signs of x and of t = |x| - 0.5625 selecting among asin(z), pi/2 +- asin(z) and their
/// doubles. NaN outside [-1, 1]. LReg 1 to 3, 5 and 6 are used on the way, and LReg 4 is overwritten.
#[inline(always)]
fn acos_fp32() {
    // ax = |x|; half_d = (1 - ax) * 0.5; t = ax - 0.5625.
    tti!(SfpAbs { imm: 0, src: 4, dest: 0, mode: SFPABS_FLOAT });
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: 1, mode: MAD_NEGATE_A });
    tti!(SfpMulI { imm: HALF, dest: 1, mode: MAD_NONE });
    tti!(SfpMov { src: 0, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_CUTOFF, dest: 2, mode: MAD_NONE });
    // z = sqrt(half_d), but ax where t < 0.
    sqrt_endpoint!(1, 3);
    tti!(SfpGt { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 0, dest: 3, mode: MOV_NONE });
    tti!(ALL_LANES);
    // s = z * z, and p from the top coefficient down.
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: ACOS_C6 });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: ACOS_C5 });
    tti!(SfpMad { a: 0, b: 5, c: 6, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: ACOS_C4 });
    tti!(SfpMad { a: 0, b: 5, c: 6, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: ACOS_C3 });
    tti!(SfpMad { a: 0, b: 5, c: 6, dest: 0, mode: MAD_NONE });
    load_fp32!(6, ACOS_C2);
    tti!(SfpMad { a: 0, b: 5, c: 6, dest: 0, mode: MAD_NONE });
    load_fp32!(6, ACOS_C1);
    tti!(SfpMad { a: 0, b: 5, c: 6, dest: 0, mode: MAD_NONE });
    // x_bits ^= t_bits: the sign is x's where t >= 0 and its opposite in the central interval. z takes that sign,
    // p *= s in between, and r = p * z + z.
    tti!(SfpXor { imm: 0, src: 2, dest: 4, mode: 0 });
    tti!(SfpMul { a: 0, b: 5, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 4, mode: SETSGN_FROM_DEST });
    tti!(SfpMad { a: 0, b: 4, c: 4, dest: 0, mode: MAD_NONE });
    // Where z | t has its sign bit set (the central interval, and the endpoint region of a negative x), r += pi/2.
    tti!(SfpOr { imm: 4, src: 2, dest: 4, mode: SFPOR_USE_VB });
    tti!(SfpGt { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    load_fp32!(3, PI_2);
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
    // Where t >= 0, r += r.
    tti!(SfpLe { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: 0, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
    // NaN where |x| > 1: half_d is negative there.
    tti!(SfpGt { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(ALL_LANES);
}

/// LReg 0 times the polynomial in its square: asin(z) for |z| <= 5/8 (sfpu_asin_poly_bf16). LReg 1, 5 and 6 are
/// used on the way.
#[inline(always)]
fn asin_poly_bf16() {
    // z2 = z * z, and the ratio asin(z) / z from the top coefficient down.
    tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    load_fp32!(1, ASIN_BF16_C3);
    load_fp32!(6, ASIN_BF16_C2);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, ASIN_BF16_C1);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    // C0's bit pattern is 359 below 1.0's, so the compiler makes it from LReg 10 with one integer add.
    tti!(SfpIAdd {
        imm: imm12(ASIN_BF16_C0 as i32 - ONE_BITS as i32),
        src: LREG_ONE,
        dest: 6,
        mode: IADD_IMM | IADD_CC_NONE
    });
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 5, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 5, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
}

/// LReg 3 to its arcsine, in the lanes enabled, for a value in [-1, 1] (sfpu_asin_range_reduced_bf16): the
/// polynomial on |val| below 0.625, and from there on pi/2 - 2 * asin(sqrt((1 - |val|) / 2)). It runs inside the
/// caller's `v_if`. LReg 0, 1 and 4 to 7 are used on the way.
#[inline(always)]
fn asin_range_reduced_bf16() {
    // abs_v = |val|; endpoint = abs_v - 0.625.
    tti!(SfpAbs { imm: 0, src: 3, dest: 5, mode: SFPABS_FLOAT });
    tti!(SfpMov { src: 5, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_CUTOFF_BF16, dest: 4, mode: MAD_NONE });
    // z = sqrt((1 - abs_v) * 0.5), but abs_v where endpoint < 0.
    tti!(SfpAdd { a: LREG_ONE, b: 5, c: LREG_ONE, dest: 0, mode: MAD_NEGATE_A });
    tti!(SfpMulI { imm: HALF, dest: 0, mode: MAD_NONE });
    sqrt_custom();
    tti!(PUSH_FLAGS);
    tti!(SfpGt { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 5, dest: 0, mode: MOV_NONE });
    tti!(POP_FLAGS);
    asin_poly_bf16();
    // Where endpoint >= 0, asin_abs = pi/2 - 2 * asin_abs.
    tti!(PUSH_FLAGS);
    tti!(SfpLe { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 0, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: TWO, dest: 4, mode: MAD_NONE });
    load_fp32!(1, PI_2);
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 1, dest: 0, mode: MAD_NEGATE_A });
    tti!(POP_FLAGS);
    // val's sign on the result.
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 3, mode: SETSGN_FROM_DEST });
}

/// LReg 2 takes the arcsine of LReg 3, for a 16-bit Dst (sfpu_asin_bf16): NaN, and where |val| <= 1 the
/// range-reduced arcsine. LReg 0, 1 and 4 to 7 are used on the way, and LReg 3 is overwritten.
#[inline(always)]
fn asin_bf16() {
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(SfpAbs { imm: 0, src: 3, dest: 0, mode: SFPABS_FLOAT });
    tti!(SfpLe { imm: 0, src: LREG_ONE, dest: 0, mode: SFPCMP_SET_CC });
    asin_range_reduced_bf16();
    tti!(SfpMov { src: 3, dest: 2, mode: MOV_NONE });
    tti!(ALL_LANES);
}

/// LReg 2 takes the arccosine of LReg 3, for a 16-bit Dst (sfpu_acos_bf16): NaN, and where |val| <= 1 pi/2 less the
/// range-reduced arcsine. LReg 0, 1 and 4 to 7 are used on the way, and LReg 3 is overwritten.
#[inline(always)]
fn acos_bf16() {
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(SfpAbs { imm: 0, src: 3, dest: 0, mode: SFPABS_FLOAT });
    tti!(SfpLe { imm: 0, src: LREG_ONE, dest: 0, mode: SFPCMP_SET_CC });
    asin_range_reduced_bf16();
    load_fp32!(0, PI_2);
    tti!(SfpAdd { a: LREG_ONE, b: 3, c: 0, dest: 2, mode: MAD_NEGATE_A });
    tti!(ALL_LANES);
}

/// `iterations` vectors to their arcsine (calculate_asin).
pub fn calculate_asin(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            tti!(dst_load(2, 0));
            asin_fp32();
            tti!(dst_store(2, 0));
        } else {
            tti!(dst_load(3, 0));
            asin_bf16();
            tti!(to_bf16_nearest(2, 2));
            tti!(dst_store(2, 0));
        }
        tti!(NEXT_VECTOR);
    }
}

// The whole-tile BF16 acos ----------------------------------------------------------------------------------------------

/// The polynomial of the whole-tile BF16 form, in |x| (AcosBf16Config::kCoefficientBits, degree 5):
/// acos(|x|) = sqrt(1 - |x|) * (C0 + C1 * |x| + .. + C5 * |x|^5).
const ACOS_BF16_C0: u32 = 0x3fc9_0fd2; // 1.5707953
const ACOS_BF16_C1: u32 = 0xbe5b_a9b0; // -0.2145145
const ACOS_BF16_C2: u32 = 0x3db4_017a; // 0.08789344
const ACOS_BF16_C3: u32 = 0xbd38_6186; // -0.04501488
const ACOS_BF16_C4: u32 = 0x3c9f_23c6; // 0.019426238
const ACOS_BF16_C5: u32 = 0xbb8f_523e; // -0.0043738177

/// Whether the SFPU reads Dst as BF16 (bf16_dest_acos): the formats the whole-tile form is fitted on.
fn bf16_dest_acos() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// LReg 0 takes the square root of LReg 2, which is not negative (ttpoly::acos::basis_sqrt): `sqrt_endpoint!`'s
/// algorithm, with the seed and the coefficients loaded where they are used instead of programmed by an init. LReg 4
/// to 6 are used on the way, and LReg 2 is overwritten.
#[inline(always)]
fn basis_sqrt() {
    // y = seed - (x's bits >> 1), an estimate of 1 / sqrt(x).
    tti!(shift_right_1(2, 0));
    load_fp32!(4, SQRT_23_BIT_SEED);
    tti!(SfpIAdd { imm: 0, src: 4, dest: 0, mode: IADD_SUB | IADD_CC_NONE });
    // xy = x * y; c = -y * xy; y = y * (c1 + c * (c2 + c)).
    tti!(SfpMul { a: 2, b: 0, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 4, c: LREG_ZERO, dest: 4, mode: MAD_NEGATE_A });
    load_fp32!(5, SQRT_23_BIT_C2);
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 5, dest: 5, mode: MAD_NONE });
    load_fp32!(6, SQRT_23_BIT_C1);
    tti!(SfpMad { a: 4, b: 5, c: 6, dest: 4, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 4, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    // xy = x * y, now close to the root, in x's place; one_minus_xyy = 1 - y * xy; the root is
    // one_minus_xyy * (xy * 0.5) + xy.
    tti!(SfpMul { a: 2, b: 0, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 2, c: LREG_ONE, dest: 0, mode: MAD_NEGATE_A });
    tti!(SfpMov { src: 2, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: HALF, dest: 4, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: 2, dest: 0, mode: MAD_NONE });
}

/// A whole tile to its arccosine, for a BF16 Dst (calculate_acos_bf16: bf16::acos::calculate_sqrt_factored on
/// AcosBf16Config). Each of the 32 vectors is read and written at its own offset from the row counter, which
/// stays. NaN outside [-1, 1].
#[inline(never)]
fn calculate_acos_bf16() {
    for d in 0..32 {
        push(dst_load(1, d));
        // magnitude = |input|, and the polynomial in it from the top coefficient down (eval_polynomial).
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 2, mode: SETSGN_IMM });
        load_fp32!(0, ACOS_BF16_C5);
        load_fp32!(3, ACOS_BF16_C4);
        tti!(SfpMad { a: 0, b: 2, c: 3, dest: 0, mode: MAD_NONE });
        load_fp32!(3, ACOS_BF16_C3);
        tti!(SfpMad { a: 0, b: 2, c: 3, dest: 0, mode: MAD_NONE });
        load_fp32!(3, ACOS_BF16_C2);
        tti!(SfpMad { a: 0, b: 2, c: 3, dest: 0, mode: MAD_NONE });
        load_fp32!(3, ACOS_BF16_C1);
        tti!(SfpMad { a: 0, b: 2, c: 3, dest: 0, mode: MAD_NONE });
        load_fp32!(3, ACOS_BF16_C0);
        tti!(SfpMad { a: 0, b: 2, c: 3, dest: 3, mode: MAD_NONE });
        // The polynomial times sqrt(1 - magnitude) (sqrt_factored_product).
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: LREG_ONE, dest: 2, mode: MAD_NEGATE_A });
        basis_sqrt();
        tti!(SfpMul { a: 3, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // For a negative input, pi less that (sqrt_factored_reflect).
        tti!(SfpGt { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        load_fp32!(2, PI);
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: 2, dest: 0, mode: MAD_NEGATE_A });
        tti!(ALL_LANES);
        // NaN where |input| > 1 (mirrored_class_terminals with the bound 1.0 and no signed endpoints).
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 1, mode: SETSGN_IMM });
        tti!(SfpGt { imm: 0, src: LREG_ONE, dest: 1, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
        tti!(ALL_LANES);
        tti!(to_bf16_nearest(0, 0));
        push(dst_store(0, d));
    }
}

/// `iterations` vectors to their arccosine (calculate_acos). A whole tile of a BF16 Dst goes to the form fitted on
/// BF16 data; a 16-bit Dst of another format, or part of a tile, takes the form asin's is made of.
pub fn calculate_acos(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest_acos() {
        calculate_acos_bf16();
        return;
    }
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            tti!(dst_load(4, 0));
            acos_fp32();
            tti!(dst_store(0, 0));
        } else {
            tti!(dst_load(3, 0));
            acos_bf16();
            tti!(to_bf16_nearest(2, 2));
            tti!(dst_store(2, 0));
        }
        tti!(NEXT_VECTOR);
    }
}
