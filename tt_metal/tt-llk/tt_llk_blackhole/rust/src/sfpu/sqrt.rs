// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Square root and reciprocal square root of a float tile (ckernel_sfpu_sqrt.h; ckernel_sfpu_rsqrt.h's kernel is
//! this one with the reciprocal asked for, in rsqrt.rs). Both start from a guess at `1 / sqrt(x)` made of x's bits
//! and correct it by one of the two algorithms of the paper the C++ header cites: SQRT_10-bits in approximation
//! mode, SQRT_23-bits otherwise.
//!
//! The C++ body is one template over the algorithm, the reciprocal and the fast form, and the compiler assigns the
//! LRegs anew in every instance of it. So a stretch that several instances run takes its LRegs as arguments (the
//! macros below), and `body` has the assignment of each instance.
use super::*;
use crate::llk::kernels::math_common;

/// Algorithm SQRT_23-bits' seed and coefficients (sqrt_23_bit_seed, sqrt_23_bit_c1, sqrt_23_bit_c2).
const SEED_23_BITS: u32 = 0x5f11_10a0;
const C1_23_BITS: u32 = 0x4012_14c9; // 2.2825186
const C2_23_BITS: u32 = 0x4010_3626; // 2.2533049

/// Algorithm SQRT_10-bits' seed and coefficient.
const SEED_10_BITS: u32 = 0x5f0b_3892;
const C_10_BITS: u32 = 0x3ff2_0bf7; // 1.89099014875

/// As BF16 immediates: +infinity, a quiet NaN, 0.5.
const INFINITY: u32 = 0x7f80;
const QUIET_NAN: u32 = 0x7fc0;
const HALF: u32 = 0x3f00;

/// One bit to the right, as SFPSHFT's 12-bit immediate.
const RIGHT_1: u32 = (-1i32 as u32) & 0xfff;
/// One off the exponent, as SFPDIVP2's 12-bit immediate.
const EXPONENT_MINUS_1: u32 = (-1i32 as u32) & 0xfff;

/// sfpi's `v_else`, and the start of its `v_elseif`: the lanes of the `v_if` that the branch before did not take.
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };
/// Around a `v_if` inside another: the lane flags saved, and restored.
const SAVE_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 };
const RESTORE_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 };

/// The row counters to zero, and the algorithm's constants: its seed in programmable constant 0, its coefficients in
/// 1 and 2 (sqrt_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    // The seeds are integers too wide for 16 bits, which sfpi loads as it does the float of the same bits.
    if approximation_mode {
        set_prgm_float(LREG_PRGM0, SEED_10_BITS);
        set_prgm_float(LREG_PRGM1, C_10_BITS);
    } else {
        set_prgm_float(LREG_PRGM0, SEED_23_BITS);
        set_prgm_float(LREG_PRGM1, C1_23_BITS);
        set_prgm_float(LREG_PRGM2, C2_23_BITS);
    }
}

/// LReg `dest` takes LReg `x`'s bits with the sign shifted out (_bits_without_sign_): zero for -0.0 as for +0.0.
const fn bits_without_sign(x: u32, dest: u32) -> SfpShft {
    SfpShft { imm: 1, src: x, dest, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC }
}

/// The lanes where LReg `x` is negative, as sfpi compares a float with zero: `0 > x`.
const fn negative_lanes(x: u32) -> SfpGt {
    SfpGt { imm: 0, src: x, dest: LREG_ZERO, mode: SFPCMP_SET_CC }
}

/// The vector, x, into LReg `$x`, and the guess at `1 / sqrt(x)` into LReg `$y`: the seed less x's bits shifted
/// right by one.
macro_rules! first_guess {
    (x: $x:expr, y: $y:expr) => {
        tti!(dst_load($x, 0));
        tti!(SfpShft { imm: RIGHT_1, src: $x, dest: $y, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
        tti!(SfpIAdd { imm: 0, src: LREG_PRGM0, dest: $y, mode: IADD_SUB | IADD_CC_NONE });
    };
}

/// Algorithm SQRT_10-bits as far as the root and its reciprocal share it: the guess y, `c = x * y`, infinity, and
/// the correction `t = PRGM1 - y * c`, each in the LReg named. The compiler puts t where y was when it is c that
/// is read again (the root), and where c was when it is y (the reciprocal).
macro_rules! correction_10_bits {
    (x: $x:expr, y: $y:expr, c: $c:expr, infinity: $infinity:expr, t: $t:expr) => {
        first_guess!(x: $x, y: $y);
        tti!(SfpMul { a: $x, b: $y, c: LREG_ZERO, dest: $c, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: $infinity, format: ImmFormat::Bf16, imm: INFINITY });
        tti!(SfpMad { a: $y, b: $c, c: LREG_PRGM1, dest: $t, mode: MAD_NEGATE_A });
    };
}

/// The square root by algorithm SQRT_10-bits, left in LReg `$c`: `c * t`, and c itself where x is infinity, which
/// c is there already.
macro_rules! sqrt_10_bits {
    (x: $x:expr, y: $y:expr, c: $c:expr, infinity: $infinity:expr) => {
        correction_10_bits!(x: $x, y: $y, c: $c, infinity: $infinity, t: $y);
        // The lanes where x is not infinity: x's bits less infinity's, which replace infinity, are not zero.
        tti!(SfpIAdd { imm: 0, src: $x, dest: $infinity, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: $infinity, dest: 0, mode: SETCC_NE0 });
        tti!(SfpMul { a: $c, b: $y, c: LREG_ZERO, dest: $c, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

/// The reciprocal square root by algorithm SQRT_10-bits, left in LReg 0: `y * t` where x is neither infinity nor a
/// zero, with NaN for a negative x unless `fast_approx`; elsewhere infinity's bits less x's, which is zero for
/// infinity and an infinity of x's sign for a zero.
fn rsqrt_10_bits(fast_approx: bool) {
    // x is in LReg 1, y in 0, c and then t in 2, infinity in 4.
    correction_10_bits!(x: 1, y: 0, c: 2, infinity: 4, t: 2);
    // infinity_minus_x_bits, in LReg 3, and the lanes where it is not zero.
    tti!(SfpMov { src: 1, dest: 3, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: 4, dest: 3, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
    // Of those, the lanes where x has a magnitude. Its bits without the sign go to x's own LReg when x is not read
    // again, and else to infinity's.
    let magnitude = if fast_approx { 1 } else { 4 };
    push(bits_without_sign(1, magnitude));
    push(SfpSetCc { imm: 0, src: magnitude, dest: 0, mode: SETCC_NE0 });
    tti!(SfpMul { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    if !fast_approx {
        tti!(SAVE_LANES);
        tti!(negative_lanes(1));
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
        tti!(RESTORE_LANES);
    }
    tti!(OTHER_LANES);
    tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
}

/// Algorithm SQRT_23-bits as far as the root and its reciprocal share it. x goes into LReg `$x`. Left behind: y,
/// the guess corrected once, in LReg 0; `x * y` in LReg `$xy`; `1 - x * y * y` in LReg `$one_minus_xyy`; infinity
/// in LReg 3. LReg 4 is used on the way.
macro_rules! correction_23_bits {
    (x: $x:expr, xy: $xy:expr, one_minus_xyy: $one_minus_xyy:expr) => {
        first_guess!(x: $x, y: 0);
        // c = -y * (x * y), in the product's LReg.
        tti!(SfpMul { a: $x, b: 0, c: LREG_ZERO, dest: $xy, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: $xy, c: LREG_ZERO, dest: $xy, mode: MAD_NEGATE_A });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: INFINITY });
        // y = y * (PRGM1 + c * (PRGM2 + c)). The inner sum is an SFPADD, which multiplies its first operand by one.
        tti!(SfpAdd { a: LREG_ONE, b: LREG_PRGM2, c: $xy, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: $xy, b: 4, c: LREG_PRGM1, dest: $xy, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: $xy, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMul { a: $x, b: 0, c: LREG_ZERO, dest: $xy, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: $xy, c: LREG_ONE, dest: $one_minus_xyy, mode: MAD_NEGATE_A });
    };
}

/// The square root by algorithm SQRT_23-bits, left in LReg 0: `one_minus_xyy * half_xy + xy` where x's bits, as an
/// integer, are below infinity's, and y as it is elsewhere. LReg 5 takes half_xy.
macro_rules! sqrt_23_bits {
    (x: $x:expr, xy: $xy:expr) => {
        correction_23_bits!(x: $x, xy: $xy, one_minus_xyy: 4);
        // half_xy: a copy of the product, times the immediate.
        tti!(SfpMov { src: $xy, dest: 5, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: HALF, dest: 5, mode: MAD_NONE });
        // The lanes where x's bits less infinity's, which replace infinity, are negative.
        tti!(SfpIAdd { imm: 0, src: $x, dest: 3, mode: IADD_SUB });
        tti!(SfpMad { a: 4, b: 5, c: $xy, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
    };
}

/// The reciprocal square root by algorithm SQRT_23-bits, left in LReg 0: `one_minus_xyy * half_y + y` where x is
/// neither infinity nor a zero, with NaN for a negative x unless `fast_approx`; elsewhere infinity's bits less x's,
/// as in `rsqrt_10_bits`.
fn rsqrt_23_bits(fast_approx: bool) {
    // x is in LReg 1, y in 0, the products and then one_minus_xyy in 2, infinity in 3.
    correction_23_bits!(x: 1, xy: 2, one_minus_xyy: 2);
    // half_y, in LReg 5.
    tti!(SfpDivP2 { imm: EXPONENT_MINUS_1, src: 0, dest: 5, mode: SFPDIVP2_ADD });
    // infinity_minus_x_bits, in LReg 4, and the lanes where it is not zero.
    tti!(SfpMov { src: 1, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: 3, dest: 4, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_NE0 });
    // Of those, the lanes where x has a magnitude. Its bits without the sign go to x's own LReg when x is not read
    // again, and else to infinity's.
    let magnitude = if fast_approx { 1 } else { 3 };
    push(bits_without_sign(1, magnitude));
    push(SfpSetCc { imm: 0, src: magnitude, dest: 0, mode: SETCC_NE0 });
    tti!(SfpMad { a: 2, b: 5, c: 0, dest: 0, mode: MAD_NONE });
    if !fast_approx {
        tti!(SAVE_LANES);
        tti!(negative_lanes(1));
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
        tti!(RESTORE_LANES);
    }
    tti!(OTHER_LANES);
    tti!(SfpMov { src: 4, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
}

/// The square root's edge cases, which the fast form leaves out: a zero of either sign gives x itself, since the
/// corrections cannot produce a signed zero, and any other negative x gives NaN (infinity once packed as BF16).
/// x is in LReg 1 and the root in LReg 0, as both instances that come here have them; LReg 2 is used on the way.
fn sqrt_edges() {
    tti!(bits_without_sign(1, 2));
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
    tti!(OTHER_LANES);
    tti!(negative_lanes(1));
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(ALL_LANES);
}

/// The square root, or its reciprocal, of the vector at the row counter (_calculate_sqrt_body_ on `dst_reg[0]`).
/// Returns the LReg the result is left in.
///
/// `is_fp32_dest_acc_en` is not an argument of the C++ body. It is one here because the compiler's assignment of
/// LRegs in an instance also depends on what follows the body, which is the rounding for a 16-bit Dst.
#[inline(always)]
fn body(approximate: bool, reciprocal: bool, fast_approx: bool, is_fp32_dest_acc_en: bool) -> u32 {
    let y = match (approximate, reciprocal) {
        (true, true) => {
            rsqrt_10_bits(fast_approx);
            0
        }
        // Each of the root's three instances has an assignment of its own, and the last leaves the root in LReg 1.
        (true, false) => match (fast_approx, is_fp32_dest_acc_en) {
            (false, _) => {
                sqrt_10_bits!(x: 1, y: 2, c: 0, infinity: 3);
                0
            }
            (true, false) => {
                sqrt_10_bits!(x: 3, y: 1, c: 0, infinity: 2);
                0
            }
            (true, true) => {
                sqrt_10_bits!(x: 3, y: 0, c: 1, infinity: 2);
                1
            }
        },
        (false, true) => {
            rsqrt_23_bits(fast_approx);
            0
        }
        // x and the product trade LRegs between the root's two instances.
        (false, false) => {
            if fast_approx {
                sqrt_23_bits!(x: 2, xy: 1);
            } else {
                sqrt_23_bits!(x: 1, xy: 2);
            }
            0
        }
    };
    if !fast_approx && !reciprocal {
        sqrt_edges();
    }
    y
}

/// `iterations` vectors to their square root, or to its reciprocal (_calculate_sqrt_internal_). With a 16-bit Dst
/// the result is rounded to the nearest BF16 before the store.
pub fn calculate_internal(
    iterations: u32,
    approximation_mode: bool,
    is_fp32_dest_acc_en: bool,
    reciprocal: bool,
    fast_approx: bool,
) {
    for _ in 0..iterations {
        let y = body(approximation_mode, reciprocal, fast_approx, is_fp32_dest_acc_en);
        if !is_fp32_dest_acc_en {
            // sfpi's convert to vFloat16b with RoundMode::Nearest. The float conversions do not read `b`, which the
            // compiler sets to 9.
            push(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: y,
                dest: y,
                mode: STOCH_FP32_TO_BF16,
            });
        }
        push(dst_store(y, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors to their square root (calculate_sqrt): by algorithm SQRT_10-bits in approximation mode and
/// SQRT_23-bits otherwise, and without the handling of zeros and negative values when `fast_approx`.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool, fast_approx: bool) {
    calculate_internal(iterations, approximation_mode, is_fp32_dest_acc_en, false, fast_approx);
}
