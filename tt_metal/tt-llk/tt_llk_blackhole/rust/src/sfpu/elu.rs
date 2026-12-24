// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! ELU of a float tile: x where x >= 0, else slope * (exp(x) - 1) (ckernel_sfpu_elu.h, and the whole-tile BF16 form
//! of ckernel_sfpu_elu_bf16.h, ckernel_sfpu_elu_bf16_cascade_dense.h, ckernel_sfpu_elu_bf16_dense_polynomial.h and
//! ckernel_sfpu_elu_bf16_horner.h).
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

// A copy from ckernel_sfpu_expm1_cw.h, to merge with that header's kernel -----------------------------------------
//
// exp(x) - 1 by Cody-Waite range reduction, x = k * ln2 + r with |r| <= ln2 / 2, and a polynomial:
// expm1(r) = r * h(r), and exp(x) - 1 = (2^k - 1) + 2^k * expm1(r). celu.rs and selu.rs hold the same copy.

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

// ELU -------------------------------------------------------------------------------------------------------------

/// 1.0 as FP32 bits: the slope the compiler folds out of the kernel.
const ONE: u32 = 0x3f80_0000;

/// LReg `lreg` rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`). The mode reads no
/// second LReg, and the compiler leaves the constant zero's in that field.
const fn to_bf16_nearest(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

/// The row counters to zero, and the Cody-Waite constants of the exponential (elu_init). Follows the frame's
/// `init_once`.
pub fn init() {
    math_common::reset_counters();
    expm1_cw_init_prgm_consts();
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_elu): the formats the whole-tile BF16 form below is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// `iterations` vectors to their ELU with slope `slope`, an FP32 bit pattern (calculate_elu). A whole tile that the
/// SFPU reads as BF16 takes the fitted form when the slope is the one it is fitted for. Otherwise, with a 16-bit Dst,
/// the result is rounded to BF16 before the store.
///
/// The C++ test passes the slope as a constant, 1.0, and its compiler drops the multiplication by it: with that
/// slope and a 32-bit Dst the loop below issues the compiled kernel's instructions. The C++ test has no kernel to
/// follow for the rest, which keeps that kernel's LRegs: another slope is held in LReg 7, which it leaves free, and
/// the rounding for a 16-bit Dst is added before the store.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, slope: u32) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() && slope == BF16_SLOPE {
        calculate_bf16();
        return;
    }
    if slope != ONE {
        load_float(7, slope);
    }
    // h's two top coefficients, held in LReg 3 and 2 for the whole loop.
    load_fp32!(3, CW_EXPM1_H_TOP1);
    load_fp32!(2, CW_EXPM1_H_TOP0);
    for _ in 0..iterations {
        tti!(dst_load(1, 0));
        // The clamp's bound goes through LReg 0 to LReg 4, and a copy of x into LReg 0: the helper clamps its
        // argument in place, and x is read again below.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: CW_LOWER_BOUND_BF16 });
        tti!(SfpMov { src: 0, dest: 4, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_ALL_LANES });
        expm1_cw_clamped_prgm!(x: 0, k: 4, tmp: 5, coef: 6, h_top1: 3, h_top0: 2, product: 4, result: 0);
        if slope != ONE {
            tti!(SfpMul { a: 7, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        }
        // v_if(x >= 0.0f), as 0.0 <= x: the result is x there.
        tti!(SfpLe { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        if !is_fp32_dest_acc_en {
            tti!(to_bf16_nearest(0));
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// The whole-tile BF16 form ----------------------------------------------------------------------------------------
//
// The fit (EluBf16Config): x is held at or above the lower bound; from there to zero the result is a polynomial of
// degree 8, from zero up the identity; and the result is held at or above the terminal value, -1.

/// The slope the fit is for, 1.0, as FP32 bits (elu_bf16_slope_bits).
const BF16_SLOPE: u32 = ONE;
/// The lower bound, as the BF16 immediate of SFPLOADI (kLowerBits).
const BF16_LOWER_BOUND_BF16: u32 = 0xc0c8; // -6.25
// The polynomial's coefficients from the highest (kLutBits 11 down to 5); c1 is 1.0 and c0 is 0.0, which the
// constant LRegs hold. The top two are exact as BF16, one SFPLOADI each.
const BF16_C8_BF16: u32 = 0x3605; // 1.9818544387817383e-06
const BF16_C7_BF16: u32 = 0x3880; // 6.103515625e-05
const BF16_C6: u32 = 0x3a5c_41d7; // 0.0008402144885621965
const BF16_C5: u32 = 0x3be4_7be7; // 0.006972778122872114
const BF16_C4: u32 = 0x3d22_c6db; // 0.0397404246032238
const BF16_C3: u32 = 0x3e29_5070; // 0.1653459072113037
const BF16_C2: u32 = 0x3eff_db9e; // 0.499722421169281

/// One step of Horner's rule on both vectors of a pair (polynomial_transport_rungs): the results, in LReg 3 and 0,
/// times x1 and x2, in LReg 2 and 1, plus the coefficient in LReg `$c`.
macro_rules! bf16_rung {
    ($c:expr) => {
        tti!(SfpMad { a: 3, b: 2, c: $c, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: $c, dest: 0, mode: MAD_NONE });
    };
}

/// A whole BF16 tile (calculate_elu_bf16, which is calculate_dense_polynomial on EluBf16Config): two vectors at a
/// time, each addressed from the row counter, which stays.
#[inline(never)]
fn calculate_bf16() {
    for pair in 0..16 {
        let d = 2 * pair;
        push(dst_load(2, d));
        push(dst_load(1, d + 1));
        // x = max(x, lower bound) (dense_lower_clamp); the bound is loaded again for the second vector, as SFPSWAP
        // leaves the minimum in its LReg.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_LOWER_BOUND_BF16 });
        tti!(SfpSwap { a: 2, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_LOWER_BOUND_BF16 });
        tti!(SfpSwap { a: 1, b: 0, mode: SWAP_MIN_MAX });
        // The polynomial on both (eval_seg_dual on segment 0). Both results start as c8, so one LReg serves the
        // first step's two multiplications.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_C8_BF16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: BF16_C7_BF16 });
        tti!(SfpMad { a: 0, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
        load_fp32!(4, BF16_C6);
        bf16_rung!(4);
        load_fp32!(4, BF16_C5);
        bf16_rung!(4);
        load_fp32!(4, BF16_C4);
        bf16_rung!(4);
        load_fp32!(4, BF16_C3);
        bf16_rung!(4);
        load_fp32!(4, BF16_C2);
        bf16_rung!(4);
        bf16_rung!(LREG_ONE);
        bf16_rung!(LREG_ZERO);
        // The identity's segment, of degree 1 with the coefficients 1.0 and 0.0 (eval_seg_dual on segment 1):
        // 1.0 * x + 0.0, to LReg 5 and 4.
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
        // v_if(x1 >= 0.0f), as 0.0 <= x1: the first result is the identity's there. The compare is x1's last use, so
        // the compiler moves the polynomial's result into its LReg, in every lane, and writes over that.
        tti!(SfpLe { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 3, dest: 2, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: 5, dest: 2, mode: MOV_NONE });
        tti!(ALL_LANES);
        // The same for the second.
        tti!(SfpLe { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 4, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        // The first result on to LReg 1, then both held at or above the terminal value, -1 (dense_lower_clamp).
        tti!(SfpMov { src: 2, dest: 1, mode: MOV_ALL_LANES });
        tti!(SfpSwap { a: 1, b: LREG_NEG_ONE, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: 0, b: LREG_NEG_ONE, mode: SWAP_MIN_MAX });
        tti!(to_bf16_nearest(1));
        tti!(to_bf16_nearest(0));
        push(dst_store(1, d));
        push(dst_store(0, d + 1));
    }
}
