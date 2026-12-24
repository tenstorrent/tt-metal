// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! xIELU of a float tile (ckernel_sfpu_xielu.h): the expanded integral of ELU, after "Deriving Activation Functions
//! Using Integration" (https://arxiv.org/abs/2411.13010), with its two parameters `alpha_p` and `alpha_n` and with
//! beta at 0.5:
//!
//! - `x > 0`: `alpha_p * x * x + beta * x`;
//! - otherwise `alpha_n * e + beta * x`, where `e` is `expm1(x) - x`, computed by the piece `x` is in:
//!   - `x >= -1e-6`: `expm1(-1e-6) - x`;
//!   - `x > -0.5`: `x * x * P(x)`, a polynomial fitted to `(expm1(x) - x) / x^2`, which has no cancellation;
//!   - else: `exp(x) - 1 - x`, the exponential by a reduction of `x` by a multiple of ln 2 (`neg_exp_f32`).
//!
//! Every piece ends in the C++ kernel's `_xielu_mad_`: a multiply-add, rounded to BF16 for a 16-bit Dst, and the
//! store. The pieces are an sfpi `v_if` chain, so every vector runs all four, each storing to its own lanes.
//!
//! The alphas are constants of the C++ caller, and the compiler folds an alpha of 1.0 out of the kernel, which also
//! changes the LRegs the rest is in. So the kernel is a function generic over that and over the LRegs that move, in
//! two instances: the alphas folded out, and the alphas in LRegs.
use super::*;
use crate::llk::kernels::math_common;

const ONE: u32 = 0x3f80_0000; // 1.0

const INV_LN2: u32 = 0x3fb8_aa3b; // 1.4426950408889634: 1 / ln 2
const EPS: u32 = 0xb586_37bd; // -1e-6
const EXPM1_EPS: u32 = 0xb586_37b9; // -0.0000009999995427: expm1(-1e-6)

// As BF16 immediates: beta, and the bound between the polynomial and the exponential.
const BETA_BF16: u32 = 0x3f00; // 0.5
const NEG_HALF_BF16: u32 = 0xbf00; // -0.5

// (expm1(x) - x) / x^2 = C2 + C3 x + .. + C7 x^5 on [-0.5, 0.5].
const EXPM1_C2: u32 = 0x3f00_0001; // 0.500000059604644775390625
const EXPM1_C3: u32 = 0x3e2a_aaab; // 0.16666667163372039794921875
const EXPM1_C4: u32 = 0x3d2a_a903; // 4.16650883853435516357421875e-2
const EXPM1_C5: u32 = 0x3c08_87ed; // 8.333188481628894805908203125e-3
const EXPM1_C6: u32 = 0x3ab7_8d51; // 1.400390756316483020782470703125e-3
const EXPM1_C7: u32 = 0x3951_4899; // 1.99588379473425447940826416015625e-4

// The exponential: the bound `x / ln 2` is clamped to from below, as a BF16 immediate, and -ln 2 in a high part,
// whose product with an integer in range is exact, and a low part.
const UNDERFLOW_THRESHOLD_BF16: u32 = 0xc2fd; // -126.5
const NEG_LN2_HI: u32 = 0xbf31_7000; // -0.693115234375
const NEG_LN2_LO: u32 = 0xb805_fdf4; // -3.19461832987e-05

// exp(r) = 1 + r + C2 r^2 + .. + C7 r^7, the Taylor series. C2, 0.5, is exact as BF16.
const EXP_C2_BF16: u32 = 0x3f00; // 1 / 2!
const EXP_C3: u32 = 0x3e2a_aaab; // 1 / 3!
const EXP_C4: u32 = 0x3d2a_aaab; // 1 / 4!
const EXP_C5: u32 = 0x3c08_8889; // 1 / 5!
const EXP_C6: u32 = 0x3ab6_0b61; // 1 / 6!
const EXP_C7: u32 = 0x3950_0d01; // 1 / 7!

// 1.5 * 2^23 as BF16 immediates, plus and minus: added to a float it leaves the float's nearest integer in the
// sum's low mantissa bits (c231).
const C231_BF16: u32 = 0x4b40; // 12582912.0
const NEG_C231_BF16: u32 = 0xcb40; // -12582912.0

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// One step of Horner's rule, as PolynomialEvaluator::eval compiles: the next coefficient down into LReg `$coef`,
/// and `$acc = $x * $acc + $coef`.
macro_rules! horner_step {
    ($x:expr, $acc:expr, $coef:expr, $bits:expr) => {
        load_fp32!($coef, $bits);
        tti!(SfpMad { a: $x, b: $acc, c: $coef, dest: $acc, mode: MAD_NONE });
    };
}

/// The end of _xielu_mad_: the piece's result, in LReg `$result`, rounded to the nearest BF16 if Dst is 16 bits wide
/// (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`), and stored to the lanes of the piece. A float conversion
/// does not read `b`; the compiler names the constant zero there.
macro_rules! store_result {
    ($result:expr, $is_fp32_dest_acc_en:expr) => {
        if !$is_fp32_dest_acc_en {
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: $result,
                dest: $result,
                mode: STOCH_FP32_TO_BF16
            });
        }
        tti!(dst_store($result, 0));
    };
}

/// An sfpi `v_elseif` or `v_else`: the lanes the pieces so far have not taken. A `v_elseif` then saves them, for
/// its compare to narrow, and the `v_endif` restores once per save.
const ELSE: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };
const SAVE_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 };
const RESTORE_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 };

/// The row counters to zero, and the constants of the two pieces next to zero: 1 / ln 2, -1e-6 and expm1(-1e-6)
/// (xielu_init). Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, INV_LN2);
    set_prgm_float(LREG_PRGM1, EPS);
    set_prgm_float(LREG_PRGM2, EXPM1_EPS);
}

// The LRegs that are the same in both instances: `x`, which the last piece overwrites with its result, a temporary,
// and where the alphas are when they are in LRegs.
const X: u32 = 0;
const T: u32 = 1;
const ALPHA_N: u32 = 2;
const ALPHA_P: u32 = 3;

/// `iterations` vectors to their xIELU with the parameters `alpha_p` and `alpha_n`, FP32 bit patterns
/// (calculate_xielu).
///
/// The C++ test passes both alphas as the constant 1.0, and its compiler drops the multiplications by them: with
/// those values this issues that kernel's instructions. With any other it issues what the compiler does for alphas
/// it does not know: both loaded into LRegs, each in two halves, and multiplied by. The compiler makes something
/// else again of other constants it does know (one alpha at 1.0 beside another value, a value a constant LReg holds,
/// a value exact as BF16 or FP16): those forms are not reproduced.
#[inline(never)]
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, alpha_p: u32, alpha_n: u32) {
    if alpha_p == ONE && alpha_n == ONE {
        calculate_xielu::<false, 2, 3, 4, 5>(iterations, is_fp32_dest_acc_en);
    } else {
        push(SfpLoadI { lreg: ALPHA_P, format: ImmFormat::UInt16, imm: alpha_p & 0xffff });
        push(SfpLoadI { lreg: ALPHA_P, format: ImmFormat::High16, imm: alpha_p >> 16 });
        push(SfpLoadI { lreg: ALPHA_N, format: ImmFormat::UInt16, imm: alpha_n & 0xffff });
        push(SfpLoadI { lreg: ALPHA_N, format: ImmFormat::High16, imm: alpha_n >> 16 });
        calculate_xielu::<true, 4, 5, 6, 7>(iterations, is_fp32_dest_acc_en);
    }
}

/// calculate_xielu for the alphas in `ALPHA_P` and `ALPHA_N` (`ALPHAS`), or for both 1.0 and folded out. `BETA`
/// holds `beta * x`. `S` holds `x * x` in the polynomial piece, `K` that polynomial's coefficients; the exponential
/// has both and `C` (`neg_exp_f32`).
fn calculate_xielu<const ALPHAS: bool, const BETA: u32, const S: u32, const K: u32, const C: u32>(
    iterations: u32,
    is_fp32_dest_acc_en: bool,
) {
    for _ in 0..iterations {
        tti!(dst_load(X, 0));
        // beta_mul_x = 0.5 * x
        tti!(SfpMov { src: X, dest: BETA, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: BETA_BF16, dest: BETA, mode: MAD_NONE });

        // v_if (x > 0.0): alpha_p * x * x + beta_mul_x.
        tti!(SfpGt { imm: 0, src: LREG_ZERO, dest: X, mode: SFPCMP_SET_CC });
        if ALPHAS {
            tti!(SfpMul { a: ALPHA_P, b: X, c: LREG_ZERO, dest: T, mode: MAD_NONE });
            tti!(SfpMad { a: T, b: X, c: BETA, dest: T, mode: MAD_NONE });
        } else {
            tti!(SfpMad { a: X, b: X, c: BETA, dest: T, mode: MAD_NONE });
        }
        store_result!(T, is_fp32_dest_acc_en);

        // v_elseif (x >= eps): the compare is of a copy of eps with x.
        tti!(ELSE);
        tti!(SAVE_LANES);
        tti!(SfpMov { src: LREG_PRGM1, dest: T, mode: MOV_ALL_LANES });
        tti!(SfpLe { imm: 0, src: X, dest: T, mode: SFPCMP_SET_CC });
        // exp_term = expm1(eps) - x: an SFPADD, whose first operand the compiler fills with LReg 10, 1.0, and
        // negates.
        tti!(SfpAdd { a: LREG_ONE, b: X, c: LREG_PRGM2, dest: T, mode: MAD_NEGATE_A });
        // alpha_n * exp_term + beta_mul_x; with alpha_n folded out, an add.
        if ALPHAS {
            tti!(SfpMad { a: ALPHA_N, b: T, c: BETA, dest: T, mode: MAD_NONE });
        } else {
            tti!(SfpAdd { a: LREG_ONE, b: T, c: BETA, dest: T, mode: MAD_NONE });
        }
        store_result!(T, is_fp32_dest_acc_en);

        // v_elseif (x > -0.5)
        tti!(ELSE);
        tti!(SAVE_LANES);
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_HALF_BF16 });
        tti!(SfpGt { imm: 0, src: T, dest: X, mode: SFPCMP_SET_CC });
        // x * x, then the polynomial in T by Horner's rule, from C7 down to C2.
        tti!(SfpMul { a: X, b: X, c: LREG_ZERO, dest: S, mode: MAD_NONE });
        load_fp32!(T, EXPM1_C7);
        horner_step!(X, T, K, EXPM1_C6);
        horner_step!(X, T, K, EXPM1_C5);
        horner_step!(X, T, K, EXPM1_C4);
        horner_step!(X, T, K, EXPM1_C3);
        horner_step!(X, T, K, EXPM1_C2);
        // alpha_n * (x * x * polynomial) + beta_mul_x; with alpha_n folded out, the last product is the SFPMAD's.
        if ALPHAS {
            tti!(SfpMul { a: S, b: T, c: LREG_ZERO, dest: S, mode: MAD_NONE });
            tti!(SfpMad { a: ALPHA_N, b: S, c: BETA, dest: S, mode: MAD_NONE });
        } else {
            tti!(SfpMad { a: S, b: T, c: BETA, dest: S, mode: MAD_NONE });
        }
        store_result!(S, is_fp32_dest_acc_en);

        // v_else: exp_term = exp(x) - 1.0 - x, the exponential from S: plus -1.0, then minus x.
        tti!(ELSE);
        neg_exp_f32::<S, K, C>();
        tti!(SfpAdd { a: LREG_ONE, b: S, c: LREG_NEG_ONE, dest: T, mode: MAD_NONE });
        tti!(SfpAdd { a: LREG_ONE, b: X, c: T, dest: X, mode: MAD_NEGATE_A });
        // alpha_n * exp_term + beta_mul_x; with alpha_n folded out, an add.
        if ALPHAS {
            tti!(SfpMad { a: ALPHA_N, b: X, c: BETA, dest: X, mode: MAD_NONE });
        } else {
            tti!(SfpAdd { a: LREG_ONE, b: X, c: BETA, dest: X, mode: MAD_NONE });
        }
        store_result!(X, is_fp32_dest_acc_en);

        // v_endif
        tti!(RESTORE_LANES);
        tti!(RESTORE_LANES);
        tti!(ALL_LANES);
        tti!(NEXT_VECTOR);
    }
}

/// `exp(x)` of a negative `x` in LReg `X`, to LReg `RESULT`; zero where it underflows (_sfpu_neg_exp_f32_).
/// With `k = round(x / ln 2)` and `r = x - k ln 2`, in two steps for the precision, it is `2^k p(r)`: the
/// polynomial's exponent plus `k`. LReg `T`, `K` and `C` are used on the way, and 1 / ln 2 is in the first
/// programmable constant.
#[inline(always)]
fn neg_exp_f32<const RESULT: u32, const K: u32, const C: u32>() {
    // z = x * (1 / ln 2)
    tti!(SfpMul { a: X, b: LREG_PRGM0, c: LREG_ZERO, dest: T, mode: MAD_NONE });
    // z = max(z, -126.5): below it the result underflows (SFPSWAP: `a` takes the maximum, `b` the minimum).
    tti!(SfpLoadI { lreg: RESULT, format: ImmFormat::Bf16, imm: UNDERFLOW_THRESHOLD_BF16 });
    tti!(SfpSwap { a: T, b: RESULT, mode: SWAP_MIN_MAX });
    // k = round(z), in K as a float and in RESULT as an integer.
    round_to_nearest_int32::<K, RESULT>();
    // r_hi = k * -LN2_HI + x, then r = k * -LN2_LO + r_hi, which takes k's place.
    load_fp32!(T, NEG_LN2_HI);
    tti!(SfpMad { a: K, b: T, c: X, dest: T, mode: MAD_NONE });
    load_fp32!(C, NEG_LN2_LO);
    tti!(SfpMad { a: K, b: C, c: T, dest: K, mode: MAD_NONE });
    // p = exp(r) in T by Horner's rule, from C7 down to the two ones, which are LReg 10.
    load_fp32!(T, EXP_C7);
    horner_step!(K, T, C, EXP_C6);
    horner_step!(K, T, C, EXP_C5);
    horner_step!(K, T, C, EXP_C4);
    horner_step!(K, T, C, EXP_C3);
    tti!(SfpLoadI { lreg: C, format: ImmFormat::Bf16, imm: EXP_C2_BF16 });
    tti!(SfpMad { a: K, b: T, c: C, dest: T, mode: MAD_NONE });
    tti!(SfpMad { a: K, b: T, c: LREG_ONE, dest: T, mode: MAD_NONE });
    tti!(SfpMad { a: K, b: T, c: LREG_ONE, dest: T, mode: MAD_NONE });
    // new_exp = p's exponent, as the float holds it, plus k: it takes r's place.
    tti!(SfpExExp { imm: 0, src: T, dest: K, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: RESULT, dest: K, mode: IADD_CC_NONE });
    // v_if (new_exp >= 1), inside the caller's v_else. The compiler loads the 1 and then does not read it: it
    // compares with zero instead, as the lanes where 0 - new_exp is negative, on a copy of new_exp, which the
    // subtraction overwrites.
    tti!(SAVE_LANES);
    tti!(SfpLoadI { lreg: RESULT, format: ImmFormat::UInt16, imm: 1 });
    tti!(SfpMov { src: K, dest: RESULT, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: RESULT, mode: IADD_SUB });
    // result = 0.0, the source's first statement, issued here: to every lane, whatever the compare enabled.
    tti!(SfpMov { src: LREG_ZERO, dest: RESULT, mode: MOV_ALL_LANES });
    // result = setexp(p, new_exp): SFPSETEXP takes the exponent from `dest`, so new_exp goes there first.
    tti!(SfpMov { src: K, dest: RESULT, mode: MOV_NONE });
    tti!(SfpSetExp { imm: 0, src: T, dest: RESULT, mode: SETEXP_NONE });
    // v_endif
    tti!(RESTORE_LANES);
}

/// LReg `T`, a float `z`, rounded to the nearest integer: as a float to LReg `K`, as an integer to LReg `K_INT`
/// (_sfpu_round_to_nearest_int32_ of ckernel_sfpu_exp.h; a copy, to merge with that header's kernel). `z + c231`
/// has the integer in its low mantissa bits: less c231 as a float it is `k`, and less c231's bit pattern, as an
/// integer, `k_int`. `T` is left holding the sum.
#[inline(always)]
fn round_to_nearest_int32<const K: u32, const K_INT: u32>() {
    // c231 in an LReg, for its bit pattern; the two float additions take it as an immediate.
    tti!(SfpLoadI { lreg: K_INT, format: ImmFormat::Bf16, imm: C231_BF16 });
    tti!(SfpAddI { imm: C231_BF16, dest: T, mode: MAD_NONE });
    tti!(SfpMov { src: T, dest: K, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_C231_BF16, dest: K, mode: MAD_NONE });
    // k_int = tmp - c231, as integers.
    tti!(SfpIAdd { imm: 0, src: T, dest: K_INT, mode: IADD_SUB | IADD_CC_NONE });
}
