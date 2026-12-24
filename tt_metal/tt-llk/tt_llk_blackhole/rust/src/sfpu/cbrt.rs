// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Cube root of a float tile (ckernel_sfpu_cbrt.h): a modified version of "Fast Calculation of Cube and Inverse Cube
//! Roots Using a Magic Constant and Its Implementation on Microcontrollers" by Moroz et al.
//! <https://doi.org/10.3390/en14041058>.
//!
//! With `x = |a|` and `i` the bits of `x` as an integer, the bits `0x548c2b4b - i / 3` are a first estimate `y` of
//! `x^(-1/3)`. A polynomial in `c = x * y^3`, which is near one, gives the factor `t` that corrects `y`, and the root
//! is `x * (y * t)^2` with the sign of `a`.
//!
//! The C++ kernel is a template on the Dst width, and the compiler numbers the LRegs of the two instances
//! differently. So the kernel here is a function generic over the same switch and over the LRegs that move, with one
//! entry point that picks the instance at run time.
//!
//! Neither compiled kernel has an SFPNOP: where an instruction reads the result of the SFPMAD or SFPMUL before it,
//! Blackhole holds it back a cycle by itself.
use super::*;
use crate::llk::kernels::math_common;

// The correction of the first estimate: a polynomial in c = x * y^3 (cube_root_init).
const CORRECTION_C0: u32 = 0x3fe0_4c03; // 0x1.c09806p0
const CORRECTION_C1: u32 = 0xbfa0_1f36; // -0x1.403e6cp0
const CORRECTION_C2: u32 = 0x3f02_66d9; // 0x1.04cdb2p-1

const NEG_THIRD_256: u32 = 0xbaaa_aaab; // -0x1.555556p-10: -1/3 / 256
const MAGIC: u32 = 0x4b54_8c2c; // 0x548c2b4b / 256 + 2^23

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// The row counters to zero, and the coefficients of the correction polynomial (cube_root_init). Follows the frame's
/// `init`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, CORRECTION_C0);
    set_prgm_float(LREG_PRGM1, CORRECTION_C1);
    set_prgm_float(LREG_PRGM2, CORRECTION_C2);
}

/// `iterations` vectors to their cube root (calculate_cube_root). A 32-bit Dst takes a second correction step, a
/// 16-bit Dst the result rounded to BF16.
#[inline(never)]
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    if is_fp32_dest_acc_en {
        calculate_cube_root::<true, 1, 5, 3>(iterations);
    } else {
        calculate_cube_root::<false, 3, 4, 1>(iterations);
    }
}

/// calculate_cube_root for one Dst width. `A` holds the argument and then the result, `X` its absolute value, `M`
/// the magic constant for the whole call; LReg 0 holds the estimate `y`, and LReg 2 -1/3 / 256.
fn calculate_cube_root<const FP32: bool, const A: u32, const X: u32, const M: u32>(iterations: u32) {
    const THIRD: u32 = 2;
    load_fp32!(THIRD, NEG_THIRD_256);
    load_fp32!(M, MAGIC);
    for _ in 0..iterations {
        tti!(dst_load(A, 0));
        tti!(SfpAbs { imm: 0, src: A, dest: X, mode: SFPABS_FLOAT });
        // f = i * (-1/3 / 256) + (0x548c2b4b / 256 + 2^23), with i the bits of x as an integer, converted to a float:
        // (0x548c2b4b - i / 3) / 256 is below 2^23, so the 2^23 leaves it, an integer, in f's mantissa.
        tti!(SfpCast { src: X, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
        tti!(SfpMad { a: 0, b: THIRD, c: M, dest: 0, mode: MAD_NONE });
        // y = f's bits shifted left by 8: the exponent leaves at the top, and the mantissa is 0x548c2b4b - i / 3 again.
        tti!(SfpShft { imm: 8, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC });
        if FP32 {
            // c = (x * y) * (y * y); y *= c * (C2 * c + C1) + C0.
            tti!(SfpMul { a: X, b: 0, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
            tti!(SfpMul { a: 4, b: 6, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
            tti!(SfpMad { a: LREG_PRGM2, b: 4, c: LREG_PRGM1, dest: 6, mode: MAD_NONE });
            tti!(SfpMad { a: 4, b: 6, c: LREG_PRGM0, dest: 4, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: 4, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            // d = x * (y * y), in LReg 4; c = d * y - 1.
            tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
            tti!(SfpMul { a: X, b: 4, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
            tti!(SfpMad { a: 4, b: 0, c: LREG_NEG_ONE, dest: 0, mode: MAD_NONE });
            // t = c * (-1/3) + 1. The -1/3 is made here, every vector, from -1/3 / 256 (sfpi's addexp), in the LReg
            // x has left.
            tti!(SfpDivP2 { imm: 8, src: THIRD, dest: X, mode: SFPDIVP2_ADD });
            tti!(SfpMad { a: 0, b: X, c: LREG_ONE, dest: 0, mode: MAD_NONE });
            // d takes the argument's sign (sfpi's copysgn) in the argument's LReg; the root is d * (t * t).
            tti!(SfpSetSgn { imm: 0, src: 4, dest: A, mode: SETSGN_FROM_DEST });
            tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: A, b: 0, c: LREG_ZERO, dest: A, mode: MAD_NONE });
        } else {
            // d = x * (y * y), in x's LReg; c = d * y.
            tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
            tti!(SfpMul { a: X, b: 5, c: LREG_ZERO, dest: X, mode: MAD_NONE });
            tti!(SfpMul { a: X, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            // t = c * (C2 * c + C1) + C0.
            tti!(SfpMad { a: LREG_PRGM2, b: 0, c: LREG_PRGM1, dest: 5, mode: MAD_NONE });
            tti!(SfpMad { a: 0, b: 5, c: LREG_PRGM0, dest: 0, mode: MAD_NONE });
            // d takes the argument's sign (sfpi's copysgn) in the argument's LReg; the root is d * (t * t).
            tti!(SfpSetSgn { imm: 0, src: X, dest: A, mode: SETSGN_FROM_DEST });
            tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: A, b: 0, c: LREG_ZERO, dest: A, mode: MAD_NONE });
            // To the nearest BF16 (sfpi's convert<vFloat16b>). A float conversion does not read `b`; the compiler
            // names the constant zero there.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: A,
                dest: A,
                mode: STOCH_FP32_TO_BF16
            });
        }
        tti!(dst_store(A, 0));
        tti!(NEXT_VECTOR);
    }
}
