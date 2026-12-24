// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The complementary error function of a float tile, `erfc(x) = 1 - erf(x)` (ckernel_sfpu_erfc.h, with
//! ckernel_sfpu_erfc_bf16.h and the ckernel_sfpu_erfc_bf16_*.h it includes for a BF16 tile).
//!
//! There are two kernels. The general one works to FP32's precision: for `a = min(|x|, 5)` it computes
//! `erfc(a) = exp(-a*a) * u * Q2(2u - c)` with `u = 1 / (2 + a)`, and takes `2 - erfc(a)` where x is negative. The
//! other is fitted on BF16 data, for a whole BF16 tile: `exp(-a*a) * P(a) / Q(a)` for `a = min(|x|, 9.25)`, with the
//! positive infinity and the NaNs given their results from Dst's raw bits.
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

const TWO: u32 = 0x4000_0000; // 2.0
const NEG_TWO: u32 = 0xc000_0000; // -2.0
const NEG_ZERO: u32 = 0x8000_0000; // -0.0
const INFINITY: u32 = 0x7f80_0000; // +infinity

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact as BF16: one SFPLOADI of its high half.
macro_rules! load_bf16 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Bf16, imm: $bits >> 16 });
    };
}

/// The FP16 immediate of the FP32 bit pattern `bits`, whose value must be exact as FP16: the sign, the exponent
/// rebased from 127 to 15, and the mantissa's top ten bits.
const fn fp16_imm(bits: u32) -> u32 {
    (bits >> 31) << 15 | (((bits >> 23) & 0xff) + 15 - 127) << 10 | (bits >> 13) & 0x3ff
}

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact as FP16 and not as BF16: one SFPLOADI of the FP16
/// value.
macro_rules! load_fp16 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Fp16, imm: fp16_imm($bits) });
    };
}

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact in neither BF16 nor FP16: the low half, then the
/// high half.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// The bound of |x| (ERFC_CLAMP): beyond it the argument is taken as 5.
const CLAMP: u32 = 0x40a0_0000; // 5.0

/// ERFC_A_HI_MASK, 0xffff_f000, which clears the low 12 mantissa bits: as the 16-bit immediate SFPLOADI
/// sign-extends.
const A_HI_MASK: u32 = 0xf000;

/// The constants of exp(f): log2(e) and -ln(2) in a high and a low part, each short enough for its product to be
/// exact, the shift that rounds to a whole number (1.5 * 2**23) and its negative, and the coefficients of
/// `rho(f) = (exp(f) - 1 - f) / f**2` (ERFC_EXP_*).
const EXP_LOG2E: u32 = 0x3fb8_a000; // 1.442382812
const EXP_ROUND_SHIFT: u32 = 0x4b40_0000; // 12582912.0
const EXP_NEG_ROUND_SHIFT: u32 = 0xcb40_0000; // -12582912.0
const EXP_NEG_LN2_HI: u32 = 0xbf31_8000; // -0.693359375
const EXP_NEG_LN2_LO: u32 = 0x395e_8083; // 2.121944417e-04
const EXP_P0: u32 = 0x3ab6_4000; // 1.390457153e-03
const EXP_P1: u32 = 0x3c09_4000; // 8.377075195e-03
const EXP_C2: u32 = 0x3d2a_aae5; // 4.166688485e-02
const EXP_C3: u32 = 0x3e2a_aa11; // 1.666643702e-01
const EXP_C4: u32 = 0x3f00_0000; // 0.5

/// The centre of Q2's argument, negated (ERFC_Q_CENTER, 323/512), and Q2's coefficients (ERFC_Q_COEFFS).
const NEG_Q_CENTER: u32 = 0xbf21_8000; // -0.630859375
const Q0: u32 = 0x3f9c_4d76; // 1.221113920
const Q1: u32 = 0x3fd6_da14; // 1.678530216
const Q2: u32 = 0x3f98_bce3; // 1.193264365
const Q3: u32 = 0x3daf_1459; // 8.548802882e-02
const Q4: u32 = 0xbed9_18a6; // -4.240161776e-01
const Q5: u32 = 0xbd0c_c000; // -3.436279296e-02
const Q6: u32 = 0x3e5f_4000; // 2.180175782e-01
const Q7: u32 = 0xbd41_2000; // -4.714965820e-02
const Q8: u32 = 0xbdd0_4000; // -1.016845703e-01
const Q9: u32 = 0x3d89_0000; // 6.689453124e-02

/// The row counters to zero, and the general kernel's constants: 2.0, and Q2's c1 and c0 (erfc_init). Follows the
/// frame's `init`.
pub fn init() {
    math_common::reset_counters();
    // sfpu_reciprocal_init of ckernel_sfpu_recip.h.
    set_prgm_float(LREG_PRGM0, TWO);
    set_prgm_float(LREG_PRGM1, Q1);
    set_prgm_float(LREG_PRGM2, Q0);
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_erfc): the formats the whole-tile BF16 kernel is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// One step of Horner's rule for rho(f), with rho in LReg 0 and f in LReg 7: `rho = rho * f + LReg 2`.
const RHO_STEP: SfpMad = SfpMad { a: 0, b: 7, c: 2, dest: 0, mode: MAD_NONE };

/// One step of Horner's rule for Q2(s), with q in LReg 1 and s in LReg 2: `q = q * s + LReg 6`.
const Q_STEP: SfpMad = SfpMad { a: 1, b: 2, c: 6, dest: 1, mode: MAD_NONE };

/// `iterations` vectors to their complementary error function (calculate_erfc). A whole BF16 tile goes to the BF16
/// kernel; any other is computed to FP32's precision, as the C++ header's comment derives it.
///
/// The order is the C++ source's, which the compiler keeps: the chains of dependent multiply-adds (the reciprocal,
/// the exponential, Q2) are interleaved so that few of them wait for the result of the instruction in front. The
/// names in the comments are the C++ source's.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        calculate_bf16_tile();
        return;
    }
    for _ in 0..iterations {
        // x0, kept in LReg 5 for its sign.
        tti!(dst_load(5, 0));
        // a = min(|x0|, 5), in LReg 2 (SFPSWAP's `b` takes the minimum).
        tti!(SfpAbs { imm: 0, src: 5, dest: 2, mode: SFPABS_FLOAT });
        load_bf16!(0, CLAMP);
        tti!(SfpSwap { a: 0, b: 2, mode: SWAP_MIN_MAX });
        // d_hi = a + 2.
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: LREG_PRGM0, dest: 0, mode: MAD_NONE });
        // a_hi = a with its low 12 mantissa bits cleared (SFPAND here: LReg `imm` and `src`).
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Int16, imm: A_HI_MASK });
        tti!(SfpAnd { imm: 2, src: 1, dest: 1, mode: SFPAND_USE_VB });
        // y, the hardware's estimate of 1 / d_hi.
        tti!(SfpARecip { src: 0, dest: 3, mode: RecipMode::Recip });
        // d_lo = a + (2 - d_hi), the rounding error of d_hi. A subtraction is an add with the product negated.
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_PRGM0, dest: 4, mode: MAD_NEGATE_A });
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: 4, dest: 4, mode: MAD_NONE });
        // u0 = y * -t - 0.0 with t = d_hi * y - 2: the compiler computes -t, as -(d_hi * y) + 2, and adds -0.0.
        tti!(SfpMad { a: 0, b: 3, c: LREG_PRGM0, dest: 6, mode: MAD_NEGATE_A });
        load_bf16!(7, NEG_ZERO);
        tti!(SfpMad { a: 3, b: 6, c: 7, dest: 3, mode: MAD_NONE });
        // The factors of lo: a - a_hi in LReg 7 and a + a_hi in LReg 2. Their product is left to the multiply-add
        // that takes lo off f.
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: 2, dest: 7, mode: MAD_NEGATE_A });
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: 1, dest: 2, mode: MAD_NONE });
        // arg = -hi = -(a_hi * a_hi).
        tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 1, mode: MAD_NEGATE_A });
        // res = u0 * d_hi - 1, then res = u0 * d_lo + res.
        tti!(SfpMad { a: 3, b: 0, c: LREG_NEG_ONE, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: 4, c: 0, dest: 0, mode: MAD_NONE });
        // tmp = arg * log2(e) + 1.5 * 2**23: the add rounds the product to a whole number, j, which stays in tmp's
        // low mantissa bits.
        load_fp16!(4, EXP_LOG2E);
        load_bf16!(6, EXP_ROUND_SHIFT);
        tti!(SfpMad { a: 1, b: 4, c: 6, dest: 4, mode: MAD_NONE });
        // u = u0 - u0 * res.
        tti!(SfpMad { a: 3, b: 0, c: 3, dest: 3, mode: MAD_NEGATE_A });
        // j = tmp - 1.5 * 2**23, in a copy: tmp is needed again.
        tti!(SfpMov { src: 4, dest: 6, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: EXP_NEG_ROUND_SHIFT >> 16, dest: 6, mode: MAD_NONE });
        // f = j * -ln2_hi + arg, then f = j * -ln2_lo + f.
        load_fp16!(0, EXP_NEG_LN2_HI);
        tti!(SfpMad { a: 6, b: 0, c: 1, dest: 1, mode: MAD_NONE });
        load_fp32!(0, EXP_NEG_LN2_LO);
        tti!(SfpMad { a: 6, b: 0, c: 1, dest: 6, mode: MAD_NONE });
        // c9 into LReg 1, where q starts, and P0 into LReg 0, where rho starts.
        load_bf16!(1, Q9);
        load_fp16!(0, EXP_P0);
        // f = f - lo, as -((a - a_hi) * (a + a_hi)) + f. f is in LReg 7 from here.
        tti!(SfpMad { a: 7, b: 2, c: 6, dest: 7, mode: MAD_NEGATE_A });
        // rho(f) by Horner's rule.
        load_fp16!(2, EXP_P1);
        tti!(RHO_STEP);
        load_fp32!(2, EXP_C2);
        tti!(RHO_STEP);
        load_fp32!(2, EXP_C3);
        tti!(RHO_STEP);
        load_bf16!(2, EXP_C4);
        tti!(RHO_STEP);
        // s = u * 2 - c, in LReg 2.
        load_fp16!(2, NEG_Q_CENTER);
        tti!(SfpMad { a: 3, b: LREG_PRGM0, c: 2, dest: 2, mode: MAD_NONE });
        // Q2(s) by Horner's rule, with the two steps that end exp(f) in between.
        load_fp16!(6, Q8);
        tti!(Q_STEP);
        load_fp16!(6, Q7);
        tti!(Q_STEP);
        // h = rho * f + 1.
        tti!(SfpMad { a: 0, b: 7, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        load_fp16!(6, Q6);
        tti!(Q_STEP);
        load_fp16!(6, Q5);
        tti!(Q_STEP);
        load_fp32!(6, Q4);
        // ef = exp(f) = h * f + 1.
        tti!(SfpMad { a: 0, b: 7, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        tti!(Q_STEP);
        load_fp32!(6, Q3);
        tti!(Q_STEP);
        load_fp32!(6, Q2);
        tti!(Q_STEP);
        // sg = 1.0 under x0's sign, in x0's LReg.
        tti!(SfpSetSgn { imm: 0, src: LREG_ONE, dest: 5, mode: SETSGN_FROM_DEST });
        tti!(SfpMad { a: 1, b: 2, c: LREG_PRGM1, dest: 1, mode: MAD_NONE });
        // e = exp(-a*a) = 2**j * ef: j, shifted from tmp's low bits up to the exponent field, is added to ef's bits.
        tti!(SfpShft { imm: 23, src: 4, dest: 4, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC });
        tti!(SfpIAdd { imm: 0, src: 4, dest: 0, mode: IADD_CC_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_PRGM2, dest: 1, mode: MAD_NONE });
        // r = erfc(a) = (e * u) * q.
        tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // erfc(x) = sg * r + (1 - sg): r where x is positive, 2 - r where it is negative.
        tti!(SfpAdd { a: LREG_ONE, b: 5, c: LREG_ONE, dest: 1, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 5, b: 0, c: 1, dest: 5, mode: MAD_NONE });
        tti!(dst_store(5, 0));
        tti!(NEXT_VECTOR);
    }
}

// The BF16 kernel -----------------------------------------------------------------------------------------------------

/// ErfcBf16Config: the bound of |x| (kBoundBits); the numerator's and the denominator's coefficients (kNumerator,
/// kDenominator; the denominator's middle one is 1.0, read from its constant LReg); log2(e) (kMultiplier) and the
/// coefficients of 2**f on [0, 1) (kExpCoefficients; the constant term is 1.0); and the result of a positive NaN
/// (kPositiveNonfiniteConstant). A positive infinity's result is zero (kPositiveInfinityConstant).
const BF16_BOUND: u32 = 0x4114_0000; // 9.25
const BF16_NUM_0: u32 = 0x3f1c_b49c; // 0.61213088
const BF16_NUM_1: u32 = 0x3ea7_9f6d; // 0.327388197
const BF16_DEN_0: u32 = 0x3f1c_eb0b; // 0.612961471
const BF16_DEN_2: u32 = 0x3f16_51e0; // 0.587186813
const BF16_LOG2E: u32 = 0x3fb8_aa3b; // 1.44269502
const BF16_EXP_C1: u32 = 0x3f32_107d; // 0.695564091
const BF16_EXP_C2: u32 = 0x3e67_98ec; // 0.226169288
const BF16_EXP_C3: u32 = 0x3da0_0879; // 0.0781411603
const BF16_POSITIVE_NAN_RESULT: u32 = 0x2c4f_0000; // 2.94164693e-12

/// The exponent's bias as a float, and 2**-23, which takes a mantissa read as an integer to a fraction.
const EXPONENT_BIAS: u32 = 0x42fe_0000; // 127.0
const MANTISSA_SCALE: u32 = 0x3400_0000; // 2**-23

/// -127 and -255, as SFPIADD's 12-bit immediate.
const MINUS_127: u32 = (-127i32 as u32) & 0xfff;
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// The fields of a BF16 value as Dst holds it, read as 16 bits: the exponent in the low byte, the sign on top, the
/// mantissa between them.
const RAW_EXPONENT: u32 = 0x00ff;
const RAW_SIGN: u32 = 0x8000;
const RAW_MANTISSA: u32 = 0x7f00;

/// LReg 0 takes exp(v) for v in LReg 1 (correction_exp_leaf, with a polynomial of degree 3 and no clamp of its
/// argument): `v * log2(e) + 127` is split into its whole part, which is the result's biased exponent, and its
/// fraction f, and the result is the polynomial 2**f with that exponent added to its own. LReg 1, 4 and 5 are used
/// on the way.
#[inline(always)]
fn correction_exp() {
    // xlog2 = v * log2(e) + 127.
    load_fp32!(0, BF16_LOG2E);
    load_bf16!(4, EXPONENT_BIAS);
    tti!(SfpMad { a: 1, b: 0, c: 4, dest: 1, mode: MAD_NONE });
    // To fixed point without a conversion: the mantissa with its hidden one, shifted left by the exponent.
    tti!(SfpExExp { imm: 0, src: 1, dest: 0, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 1, dest: 1, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 0, dest: 1, mode: SFPSHFT_NONE });
    // Read as a float, that word's exponent field is the whole part (LReg 4) and its mantissa the fraction times
    // 2**23.
    tti!(SfpExExp { imm: 0, src: 1, dest: 4, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpExMan { imm: 0, src: 1, dest: 1, mode: SFPEXMAN_PAD9 });
    // f, in LReg 0.
    tti!(SfpCast { src: 1, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMulI { imm: MANTISSA_SCALE >> 16, dest: 0, mode: MAD_NONE });
    // p = 2**f by Horner's rule, in LReg 1.
    load_fp32!(1, BF16_EXP_C3);
    load_fp32!(5, BF16_EXP_C2);
    tti!(SfpMad { a: 1, b: 0, c: 5, dest: 1, mode: MAD_NONE });
    load_fp32!(5, BF16_EXP_C1);
    tti!(SfpMad { a: 1, b: 0, c: 5, dest: 1, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 0, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    // p with its exponent replaced by the whole part plus p's own biased exponent less 127 (SFPSETEXP here: the
    // exponent is `dest`'s low bits).
    tti!(SfpExExp { imm: 0, src: 1, dest: 0, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 0, dest: 4, mode: IADD_CC_NONE });
    tti!(SfpIAdd { imm: MINUS_127, src: 4, dest: 0, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_NONE });
}

/// LReg 3 takes the reciprocal of LReg 1, which must be finite and not zero (correction_finite_reciprocal): the
/// hardware's estimate y and one Newton-Raphson step, `y * -(x * y - 2) - 0.0`, with no test for the cases where
/// the step gives a NaN. LReg 1 and 5 are used on the way.
#[inline(always)]
fn finite_reciprocal() {
    tti!(SfpARecip { src: 1, dest: 3, mode: RecipMode::Recip });
    // The residual negated: -(x * y) - -2.0.
    load_bf16!(5, NEG_TWO);
    tti!(SfpMad { a: 1, b: 3, c: 5, dest: 1, mode: MAD_NEGATE_A | MAD_NEGATE_C });
    load_bf16!(5, NEG_ZERO);
    tti!(SfpMad { a: 3, b: 1, c: 5, dest: 3, mode: MAD_NONE });
}

/// LReg 0 takes erfc(x) for the vector x in LReg 2, as long as x is not a NaN or the positive infinity
/// (abs_square_correction): `exp(-a*a) * P(a) / Q(a)` for `a = min(|x|, 9.25)`, and two less that where x is
/// negative. LReg 1, 3, 4 and 5 are used on the way; LReg 2 keeps x.
#[inline(always)]
fn abs_square_correction() {
    // coordinate = min(|x|, bound), in LReg 3 (SFPSWAP's `b` takes the minimum).
    tti!(SfpSetSgn { imm: 0, src: 2, dest: 3, mode: SETSGN_IMM });
    load_bf16!(0, BF16_BOUND);
    tti!(SfpSwap { a: 0, b: 3, mode: SWAP_MIN_MAX });
    // decay = exp(-(coordinate * coordinate)), in LReg 0.
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 1, mode: MAD_NEGATE_A });
    correction_exp();
    // The numerator into LReg 4 and the denominator into LReg 1, by Horner's rule in the coordinate.
    load_fp32!(4, BF16_NUM_1);
    load_fp32!(1, BF16_DEN_2);
    load_fp32!(5, BF16_NUM_0);
    tti!(SfpMad { a: 4, b: 3, c: 5, dest: 4, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 3, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    load_fp32!(5, BF16_DEN_0);
    tti!(SfpMad { a: 1, b: 3, c: 5, dest: 1, mode: MAD_NONE });
    // quotient = numerator / denominator, and result = decay * quotient. The reciprocal takes the coordinate's LReg.
    finite_reciprocal();
    tti!(SfpMul { a: 4, b: 3, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 4, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    // Where x < 0, as 0.0 > x: result = 2 - result, which the compiler puts as the negation, by way of LReg 1, plus
    // 2.0.
    tti!(SfpGt { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 0, dest: 1, mode: MOV_NEGATE });
    tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
    tti!(SfpAddI { imm: TWO >> 16, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
}

/// The result, LReg 0, where the vector is a NaN of either sign, from its raw 16 bits in LReg 1
/// (signed_nonfinite_split_terminal): a positive NaN or infinity gets the constant of that class, and a negative
/// NaN gets the positive infinity. The negative infinity is left with what the arithmetic gave it. LReg 2 takes the
/// fields on the way.
#[inline(always)]
fn nonfinite_terminal() {
    // Where the exponent is all ones: `exponent - 0xff` is zero (SFPAND here: LReg `imm` and `src`).
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: RAW_EXPONENT });
    tti!(SfpAnd { imm: 1, src: 2, dest: 2, mode: SFPAND_USE_VB });
    tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 2, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_EQ0 });
    // Of those, where the sign is clear ...
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: RAW_SIGN });
    tti!(SfpAnd { imm: 1, src: 2, dest: 2, mode: SFPAND_USE_VB });
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 });
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_EQ0 });
    load_bf16!(0, BF16_POSITIVE_NAN_RESULT);
    // ... and of the others, where the mantissa is not zero. This compare ends the else, so the compiler does not
    // save the lane flags for it.
    tti!(SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: RAW_MANTISSA });
    tti!(SfpAnd { imm: 1, src: 2, dest: 2, mode: SFPAND_USE_VB });
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_NE0 });
    load_bf16!(0, INFINITY);
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 });
    tti!(ALL_LANES);
}

/// A whole BF16 tile (calculate_erfc_bf16, which is calculate_abs_exp_correction for ErfcBf16Config): the 32
/// vectors one at a time, each addressed by its offset from the row counter, which stays where it is. A vector is
/// read twice, as numbers for the arithmetic and as its raw 16 bits for the classes the arithmetic does not serve.
#[inline(never)]
fn calculate_bf16_tile() {
    for row in 0..32 {
        push(dst_load(2, row));
        abs_square_correction();
        push(SfpLoad { lreg: 1, format: SfpFormat::UInt16, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * row });
        nonfinite_terminal();
        // The positive infinity alone (the exponent all ones, sign and mantissa clear) gets its own limit, zero.
        tti!(SfpIAdd { imm: MINUS_255, src: 1, dest: 1, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        // To the nearest BF16. The float conversions take no second operand: the compiler fills `b` with LReg 9.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: 0,
            dest: 0,
            mode: STOCH_FP32_TO_BF16
        });
        push(dst_store(0, row));
    }
}
