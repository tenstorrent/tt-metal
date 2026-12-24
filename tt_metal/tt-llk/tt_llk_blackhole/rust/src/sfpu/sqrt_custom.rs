// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Square root of a float vector by the fast inverse square root (ckernel_sfpu_sqrt_custom.h): a guess at
//! `1 / sqrt(x)` made of x's bits, two Newton-Raphson steps on it, and the product with x.
//!
//! The C++ header's kernel works on one vector that its caller hands it, and the compiler lays it out anew in each
//! caller. This is its layout in the unary SFPU test's loop (calculate_sqrt_custom), the one caller that is
//! recorded: `NEWTON_ITERATIONS` 2, and `NEGATIVE_INFINITY_SAFE`, which that loop alone turns on.
use super::*;

/// As BF16 immediates: the upper half of the guess's magic number (sFloat16b(0x5f37)), -0.5, 1.5, -infinity, a
/// quiet NaN.
const MAGIC: u32 = 0x5f37;
const MINUS_HALF: u32 = 0xbf00;
const ONE_AND_A_HALF: u32 = 0x3fc0;
const MINUS_INFINITY: u32 = 0xff80;
const QUIET_NAN: u32 = 0x7fc0;

/// One bit to the right, as SFPSHFT's 12-bit immediate.
const RIGHT_1: u32 = (-1i32 as u32) & 0xfff;
/// Less the exponent of infinity and NaN, as SFPIADD's 12-bit immediate.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// A Newton-Raphson step on the guess: `approx = (approx * approx * neg_half_val + 1.5) * approx`. The guess is in
/// LReg `$approx` and neg_half_val in LReg 3; the square and what becomes of it go through LReg `$square`, and the
/// new guess is left in LReg 1. The compiler loads the 1.5, into LReg 4, in every step.
macro_rules! newton_step {
    (approx: $approx:expr, square: $square:expr) => {
        tti!(SfpMul { a: $approx, b: $approx, c: LREG_ZERO, dest: $square, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: ONE_AND_A_HALF });
        tti!(SfpMad { a: $square, b: 3, c: 4, dest: $square, mode: MAD_NONE });
        tti!(SfpMul { a: $square, b: $approx, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    };
}

/// The vector in LReg 0 to its square root, in LReg 0 (sfpu_sqrt_custom with `NEGATIVE_INFINITY_SAFE`). A zero,
/// an infinity and a NaN pass through as they are, but for -infinity, which gives NaN. LRegs 1 to 4 are used on
/// the way.
pub fn sqrt_custom() {
    // The lanes where val is not zero and is finite: its exponent, as the float holds it, less 255 is negative.
    tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
    tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: MINUS_255, src: 1, dest: 1, mode: IADD_IMM });
    // approx, in LReg 2: the magic number less val's bits shifted right by one.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: MAGIC });
    tti!(SfpShft { imm: RIGHT_1, src: 0, dest: 2, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
    tti!(SfpIAdd { imm: 0, src: 1, dest: 2, mode: IADD_SUB | IADD_CC_NONE });
    // neg_half_val, in LReg 3: a copy of val, times the immediate.
    tti!(SfpMov { src: 0, dest: 3, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: MINUS_HALF, dest: 3, mode: MAD_NONE });
    // The C++ loop's two steps: the guess moves from LReg 2 to LReg 1, so the second squares into LReg 2.
    newton_step!(approx: 2, square: 1);
    newton_step!(approx: 1, square: 2);
    // out, in LReg 2: val in every lane, and `approx * val` in the lanes above.
    tti!(SfpMov { src: 0, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    tti!(ALL_LANES);
    // The lanes where val's bits are -infinity's: the compiler makes the equality of a `<=` each way.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: MINUS_INFINITY });
    tti!(SfpLe { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
    tti!(SfpLe { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
    // out goes to the LReg that is stored, in every lane, and NaN over it in those lanes.
    tti!(SfpMov { src: 2, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
    tti!(ALL_LANES);
}
