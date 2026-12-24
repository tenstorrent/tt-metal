// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! CELU of a float tile: x where x >= 0, else alpha * (exp(x / alpha) - 1) (ckernel_sfpu_celu.h). Of the C++ kernel's
//! two loops this is the one for an alpha that is not negative; the other also clamps x / alpha from above and passes
//! a non-finite x through.
use super::*;
use crate::llk::kernels::math_common;

// A copy from ckernel_sfpu_expm1_cw.h, to merge with that header's kernel -----------------------------------------
//
// exp(x) - 1 by Cody-Waite range reduction, x = k * ln2 + r with |r| <= ln2 / 2, and a polynomial:
// expm1(r) = r * h(r), and exp(x) - 1 = (2^k - 1) + 2^k * expm1(r). elu.rs and selu.rs hold the same copy.

const CW_INV_LN2: u32 = 0x3fb8_aa3b; // 1.4426950408889634
const CW_NEG_LN2_HI: u32 = 0xbf31_7000; // -0.693115234375
const CW_NEG_LN2_LO: u32 = 0xb805_fdf4; // -3.19461832987e-05
// h's coefficients, from the highest: the degree-4 fit of a build without INP_FLOAT32, which is every build of the
// test. The constant term is 1.0.
const CW_EXPM1_H_TOP0: u32 = 0x3c09_37d9; // 8.3751315251e-03
const CW_EXPM1_H_TOP1: u32 = 0x3d2b_85d1; // 4.1875664145e-02
const CW_EXPM1_H_2: u32 = 0x3e2a_aa0e; // 1.6666433215e-01
const CW_EXPM1_H_1: u32 = 0x3eff_ff2d; // 4.9999371171e-01
// The bound x is clamped to from below, as the BF16 immediate of SFPLOADI: under it, k + 127 would wrap.
const CW_LOWER_BOUND_BF16: u32 = 0xc2ae; // -87.0
// 1.5 * 2^23 as BF16 immediates, plus and minus: added to a float it leaves the float's nearest integer in the low
// mantissa bits (c231).
const CW_C231_BF16: u32 = 0x4b40; // 12582912.0
const CW_NEG_C231_BF16: u32 = 0xcb40; // -12582912.0
// c231's bit pattern less the exponent bias, 127 (kC231Bias).
const CW_C231_BIAS: u32 = 0x4b3f_ff81;

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact neither as BF16
/// nor as FP16: the low half, then the high half.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// The three Cody-Waite constants into the programmable constants, where `expm1_cw_clamped_prgm!` reads them
/// (expm1_cw_init_prgm_consts).
fn expm1_cw_init_prgm_consts() {
    set_prgm_float(LREG_PRGM0, CW_INV_LN2);
    set_prgm_float(LREG_PRGM1, CW_NEG_LN2_HI);
    set_prgm_float(LREG_PRGM2, CW_NEG_LN2_LO);
}

/// exp(x) - 1 with x clamped to at least -87 (expm1_cw_clamped_prgm: expm1_cw_clamped with the Cody-Waite constants
/// in the programmable constants). On entry LReg `$x` holds x and LReg `$k` the clamp's bound: the compiler places
/// that load, and the copy of x where the caller reads x again, differently in each caller.
///
/// The compiler also gives each caller its own LRegs, so they are arguments: `$tmp` and `$coef` are two more to work
/// in, `$h_top1` holds h's second-highest coefficient, and `$h_top0` holds its highest or is `literal`, which loads
/// it every time (into `$x`, where h is built). r * h(r) goes to `$product`, which is `$x` or `$k`, and the result to
/// `$result`, which is the other.
macro_rules! expm1_cw_clamped_prgm {
    (x: $x:expr, k: $k:expr, tmp: $tmp:expr, coef: $coef:expr, h_top1: $h_top1:expr, h_top0: literal,
     product: $product:expr, result: $result:expr) => {
        expm1_cw_clamped_prgm!(@reduce $x, $k, $tmp);
        load_fp32!($x, CW_EXPM1_H_TOP0);
        expm1_cw_clamped_prgm!(@evaluate $x, $k, $tmp, $coef, $h_top1, $x, $product, $result);
    };
    (x: $x:expr, k: $k:expr, tmp: $tmp:expr, coef: $coef:expr, h_top1: $h_top1:expr, h_top0: $h_top0:expr,
     product: $product:expr, result: $result:expr) => {
        expm1_cw_clamped_prgm!(@reduce $x, $k, $tmp);
        expm1_cw_clamped_prgm!(@evaluate $x, $k, $tmp, $coef, $h_top1, $h_top0, $product, $result);
    };
    // The range reduction: clamped x stays in `$x` until r replaces it, in `$k`.
    (@reduce $x:expr, $k:expr, $tmp:expr) => {
        // x = max(x, -87) (SFPSWAP: `a` takes the maximum, `b` the minimum).
        tti!(SfpSwap { a: $x, b: $k, mode: SWAP_MIN_MAX });
        // tmp = x / ln2 + c231, which the reconstruction reads k's integer from; k_f = tmp - c231, k as a float.
        tti!(SfpLoadI { lreg: $tmp, format: ImmFormat::Bf16, imm: CW_C231_BF16 });
        tti!(SfpMad { a: $x, b: LREG_PRGM0, c: $tmp, dest: $tmp, mode: MAD_NONE });
        tti!(SfpMov { src: $tmp, dest: $k, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: CW_NEG_C231_BF16, dest: $k, mode: MAD_NONE });
        // r = x - k_f * ln2, ln2's high part and then its low part.
        tti!(SfpMad { a: $k, b: LREG_PRGM1, c: $x, dest: $x, mode: MAD_NONE });
        tti!(SfpMad { a: $k, b: LREG_PRGM2, c: $x, dest: $k, mode: MAD_NONE });
    };
    // The polynomial and the reconstruction: r is in `$k`.
    (@evaluate $x:expr, $k:expr, $tmp:expr, $coef:expr, $h_top1:expr, $h_top0:expr, $product:expr, $result:expr) => {
        // h(r) by Horner's rule, in `$x`.
        tti!(SfpMad { a: $k, b: $h_top0, c: $h_top1, dest: $x, mode: MAD_NONE });
        load_fp32!($coef, CW_EXPM1_H_2);
        tti!(SfpMad { a: $k, b: $x, c: $coef, dest: $x, mode: MAD_NONE });
        load_fp32!($coef, CW_EXPM1_H_1);
        tti!(SfpMad { a: $k, b: $x, c: $coef, dest: $x, mode: MAD_NONE });
        tti!(SfpMad { a: $k, b: $x, c: LREG_ONE, dest: $x, mode: MAD_NONE });
        // expm1(r) = r * h(r).
        tti!(SfpMul { a: $k, b: $x, c: LREG_ZERO, dest: $product, mode: MAD_NONE });
        // 2^k: tmp's bits less kC231Bias, an integer subtraction, are k + 127, which SFPSETEXP puts in 1.0's
        // exponent (it reads the exponent from its `dest`).
        load_fp32!($result, CW_C231_BIAS);
        tti!(SfpIAdd { imm: 0, src: $tmp, dest: $result, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetExp { imm: 0, src: LREG_ONE, dest: $result, mode: SETEXP_NONE });
        // (2^k - 1) + 2^k * expm1(r).
        tti!(SfpAdd { a: LREG_ONE, b: $result, c: LREG_NEG_ONE, dest: $tmp, mode: MAD_NONE });
        tti!(SfpMad { a: $result, b: $product, c: $tmp, dest: $result, mode: MAD_NONE });
    };
}

// CELU ------------------------------------------------------------------------------------------------------------

/// 1.0 as FP32 bits: the alpha, and the 1 / alpha, that the compiler folds out of the kernel.
const ONE: u32 = 0x3f80_0000;

/// LReg `lreg` rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`). The mode reads no
/// second LReg, and the compiler leaves the constant zero's in that field.
const fn to_bf16_nearest(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

/// The row counters to zero, and the Cody-Waite constants of the exponential (celu_init). Follows the frame's
/// `init_once`.
pub fn init() {
    math_common::reset_counters();
    expm1_cw_init_prgm_consts();
}

/// `iterations` vectors to their CELU; `alpha` and `alpha_recip`, 1 / alpha, are FP32 bit patterns, and alpha must
/// not be negative (calculate_celu, and celu_loop without NEG_ALPHA). With a 16-bit Dst the result is rounded to BF16
/// before the store.
///
/// The compiler allocates the LRegs of the two Dst widths differently, so each has its loop here. The C++ test passes
/// alpha and its reciprocal as constants, 1.0, and its compiler drops the multiplications by them: with those the
/// loops below issue the compiled kernel's instructions. The C++ test has no kernel to follow for another alpha,
/// which is held in LReg 6, and its reciprocal in LReg 7: both loops leave these free.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, alpha: u32, alpha_recip: u32) {
    llk_assert!(alpha & 0x8000_0000 == 0);
    if alpha != ONE {
        load_float(6, alpha);
    }
    if alpha_recip != ONE {
        load_float(7, alpha_recip);
    }
    // h's second-highest coefficient is held in an LReg for the whole loop; its highest is loaded for every vector,
    // as with alpha's reciprocal live the C++ kernel has no LReg to hold it in.
    if is_fp32_dest_acc_en {
        load_fp32!(3, CW_EXPM1_H_TOP1);
        for _ in 0..iterations {
            tti!(dst_load(2, 0));
            // The clamp's bound goes through LReg 0 to LReg 1, and the helper's argument, x / alpha, into LReg 0.
            tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: CW_LOWER_BOUND_BF16 });
            tti!(SfpMov { src: 0, dest: 1, mode: MOV_ALL_LANES });
            if alpha_recip == ONE {
                tti!(SfpMov { src: 2, dest: 0, mode: MOV_ALL_LANES });
            } else {
                tti!(SfpMul { a: 7, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
                // The helper starts with an SFPSWAP, which the hardware does not hold back for SFPMUL's result.
                tti!(SfpNop);
            }
            expm1_cw_clamped_prgm!(x: 0, k: 1, tmp: 4, coef: 5, h_top1: 3, h_top0: literal, product: 0, result: 1);
            if alpha != ONE {
                tti!(SfpMul { a: 6, b: 1, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
            }
            // v_if(x >= 0.0f), as 0.0 <= x: the result is x there.
            tti!(SfpLe { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
            tti!(SfpMov { src: 2, dest: 1, mode: MOV_NONE });
            tti!(ALL_LANES);
            tti!(dst_store(1, 0));
            tti!(NEXT_VECTOR);
        }
    } else {
        load_fp32!(1, CW_EXPM1_H_TOP1);
        for _ in 0..iterations {
            tti!(dst_load(2, 0));
            // The clamp's bound in LReg 0, and the helper's argument, x / alpha, in LReg 3.
            tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: CW_LOWER_BOUND_BF16 });
            if alpha_recip == ONE {
                tti!(SfpMov { src: 2, dest: 3, mode: MOV_ALL_LANES });
            } else {
                tti!(SfpMul { a: 7, b: 2, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
                // The helper starts with an SFPSWAP, which the hardware does not hold back for SFPMUL's result.
                tti!(SfpNop);
            }
            expm1_cw_clamped_prgm!(x: 3, k: 0, tmp: 4, coef: 5, h_top1: 1, h_top0: literal, product: 3, result: 0);
            if alpha != ONE {
                tti!(SfpMul { a: 6, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            }
            // v_if(x >= 0.0f), as 0.0 <= x: the result is x there.
            tti!(SfpLe { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
            tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
            tti!(ALL_LANES);
            tti!(to_bf16_nearest(0));
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    }
}
