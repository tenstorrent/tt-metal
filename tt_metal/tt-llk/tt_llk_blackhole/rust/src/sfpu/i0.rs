// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The modified Bessel function of the first kind of order zero, of a float tile (ckernel_sfpu_i0.h). The
//! operation's init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

// i0(x) = 1 + t (C0 + t (C1 + .. + t C10)) with t = x^2: the start of the function's power series, in which t^k
// has the coefficient 1 / (4^k k!^2).
const C10: u32 = 0x1b35_56c0; // 1.50e-22
const C9: u32 = 0x1faa_f31d; // 7.24e-20
const C8: u32 = 0x2405_bd28; // 2.90e-17
const C7: u32 = 0x2829_27bb; // 9.39e-15
const C6: u32 = 0x2c28_e28e; // 2.40e-12
const C5: u32 = 0x3001_77ae; // 4.71e-10
const C4: u32 = 0x3391_9972; // 6.78e-08
const C3: u32 = 0x36e3_8e39; // 0.000006781684028
const C2: u32 = 0x39e3_8e39; // 0.0004340277778
// The last two are exact as BF16.
const C1: u32 = 0x3c80; // 0.015625
const C0: u32 = 0x3e80; // 0.25

// The compiler's LRegs: `T` holds the input and then its square, `P` the polynomial, `C` the coefficient to add.
const P: u32 = 0;
const T: u32 = 1;
const C: u32 = 2;

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// A step of Horner's rule with an FP32 coefficient: `p = p * t + $coefficient`.
macro_rules! horner_step {
    ($coefficient:expr) => {
        load_fp32!(C, $coefficient);
        tti!(SfpMad { a: P, b: T, c: C, dest: P, mode: MAD_NONE });
    };
}

/// `iterations` vectors to `i0(x)` (calculate_i0): the polynomial above in `x * x`, by Horner's rule (the C++
/// kernel's POLYVAL10), plus one. The C++ template's APPROXIMATION_MODE changes nothing.
#[inline(never)]
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(T, 0));
        tti!(SfpMul { a: T, b: T, c: LREG_ZERO, dest: T, mode: MAD_NONE });
        // The innermost step is `C10 * t + C9` as the source has it, the coefficient second; the others are `p * t`.
        load_fp32!(P, C10);
        load_fp32!(C, C9);
        tti!(SfpMad { a: T, b: P, c: C, dest: P, mode: MAD_NONE });
        horner_step!(C8);
        horner_step!(C7);
        horner_step!(C6);
        horner_step!(C5);
        horner_step!(C4);
        horner_step!(C3);
        horner_step!(C2);
        tti!(SfpLoadI { lreg: C, format: ImmFormat::Bf16, imm: C1 });
        tti!(SfpMad { a: P, b: T, c: C, dest: P, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: C, format: ImmFormat::Bf16, imm: C0 });
        tti!(SfpMad { a: P, b: T, c: C, dest: P, mode: MAD_NONE });
        // The last multiply by t and the one, read from its constant LReg.
        tti!(SfpMad { a: P, b: T, c: LREG_ONE, dest: P, mode: MAD_NONE });
        tti!(dst_store(P, 0));
        tti!(NEXT_VECTOR);
    }
}
