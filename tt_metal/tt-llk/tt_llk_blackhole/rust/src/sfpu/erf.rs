// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The error function of a float tile (ckernel_sfpu_erf.h, with ckernel_sfpu_erf_bf16.h and
//! ckernel_sfpu_erf_bf16_cascade_signed_abs.h for a BF16 tile).
//!
//! There are two kernels. The general one evaluates a rational function P(x)/Q(x), P odd and Q even, on the value
//! clamped to [-10, 10]; it is the C++ header's fit of degree 8 over 8 (the one it has without `INP_FLOAT32`, which
//! is how the test builds it), with the reciprocal precise: the approximation mode is not here. The other is a
//! polynomial in |x| fitted on BF16 data, for a whole BF16 tile, two vectors at a time.
//!
//! Three functions here are other headers' kernels, as this one's call of them compiles, to merge with those
//! headers' ports: `reciprocal_init` and `reciprocal` (ckernel_sfpu_recip.h), and `rational_numer_denom`
//! (ckernel_sfpu_piecewise_rational.h).
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

const TWO: u32 = 0x4000_0000; // 2.0
const NEG_ZERO: u32 = 0x8000_0000; // -0.0

/// LReg `$lreg` takes the FP32 constant `$bits`, which is exact as BF16: one SFPLOADI of its high half.
macro_rules! load_bf16 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Bf16, imm: $bits >> 16 });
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

/// The constant the reciprocal's Newton-Raphson steps subtract: 2.0 (sfpu_reciprocal_init of
/// ckernel_sfpu_recip.h). The approximate reciprocal has no such step and loads nothing.
#[inline(always)]
fn reciprocal_init(approximation_mode: bool) {
    if !approximation_mode {
        set_prgm_float(LREG_PRGM0, TWO);
    }
}

/// The row counters to zero, and the reciprocal's constant (erf_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    reciprocal_init(approximation_mode);
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_erf): the formats the whole-tile BF16 kernel is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// The bound of the argument, beyond which erf is 1 to FP32's precision.
const CLAMP_BOUND: u32 = 0x4120_0000; // 10.0

/// ERF_LUT's coefficients, the fit of degree 8 over 8: the numerator's odd ones and the denominator's even ones
/// (the others are zero, and the denominator's constant term is 1.0, read from its constant LReg).
const NUM_1: u32 = 0x3f90_655c; // 1.1280932447
const NUM_3: u32 = 0x3e8d_5bf2; // 2.7609212279e-01
const NUM_5: u32 = 0x3d39_f5a5; // 4.5400281738e-02
const NUM_7: u32 = 0x3a43_3f7a; // 7.4481184425e-04
const DEN_2: u32 = 0x3f13_0b59; // 5.7439188334e-01
const DEN_4: u32 = 0x3e0c_0a32; // 1.3675764810e-01
const DEN_6: u32 = 0x3c07_bb8c; // 8.2844606784e-03
const DEN_8: u32 = 0x37d0_275d; // 2.4813862145e-05

/// One step of Horner's rule in x*x (LReg 3): `LReg $acc = LReg $acc * x*x + $coefficient`. The coefficient goes
/// through LReg 4.
macro_rules! horner_step {
    ($acc:expr, $coefficient:expr) => {
        load_fp32!(4, $coefficient);
        tti!(SfpMad { a: $acc, b: 3, c: 4, dest: $acc, mode: MAD_NONE });
    };
}

/// LReg 1 takes the numerator P(x) and LReg 0 the denominator Q(x), for x in LReg 2 and x*x in LReg 3
/// (piecewise_rational_eval_parity_numer_denom of ckernel_sfpu_piecewise_rational.h, for ERF_LUT's one segment):
/// each by Horner's rule in x*x, the numerator times x at the end. A step of one follows a step of the other, so no
/// multiply-add waits for the result of the one in front of it. LReg 4 is used on the way.
#[inline(always)]
fn rational_numer_denom() {
    load_fp32!(1, NUM_7);
    load_fp32!(0, DEN_8);
    // The denominator has one step more than the numerator, and takes it first.
    horner_step!(0, DEN_6);
    horner_step!(1, NUM_5);
    horner_step!(0, DEN_4);
    horner_step!(1, NUM_3);
    horner_step!(0, DEN_2);
    horner_step!(1, NUM_1);
    tti!(SfpMad { a: 0, b: 3, c: LREG_ONE, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
}

/// LReg 2 takes the reciprocal of LReg 0 (sfpu_reciprocal of ckernel_sfpu_recip.h, precise: sfpu_reciprocal_iter
/// with two iterations): the hardware's estimate y, improved twice by Newton-Raphson, `y = y * (2 - x * y)`. The
/// C++ source keeps `t = x * y - 2` and multiplies by `-t`, so that the second step is taken only where the first
/// `t` is negative: where x is zero or infinite `t` is the positive NaN, which the compare does not take as
/// negative, and y keeps the first step's value. LReg 0, 3 and 4 are used on the way; the 2.0 is
/// `reciprocal_init`'s.
#[inline(always)]
fn reciprocal() {
    tti!(SfpARecip { src: 0, dest: 2, mode: RecipMode::Recip });
    // t = x * y - 2.
    tti!(SfpMad { a: 0, b: 2, c: LREG_PRGM0, dest: 4, mode: MAD_NEGATE_C });
    // y1 = y * -t - 0.0, which the compiler puts as -(t * y) + -0.0.
    load_bf16!(3, NEG_ZERO);
    tti!(SfpMad { a: 4, b: 2, c: 3, dest: 3, mode: MAD_NEGATE_A });
    // The lanes where t < 0, as 0.0 > t.
    tti!(SfpGt { imm: 0, src: 4, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // The second t, negated already: -(x * y1) + 2. It takes LReg 0, as x is not needed after it.
    tti!(SfpMad { a: 0, b: 3, c: LREG_PRGM0, dest: 0, mode: MAD_NEGATE_A });
    // y = y1 * -t - 0.0. The first t's LReg holds the -0.0 now.
    load_bf16!(4, NEG_ZERO);
    tti!(SfpMad { a: 3, b: 0, c: 4, dest: 2, mode: MAD_NONE });
    tti!(ALL_LANES);
}

/// `iterations` vectors to their error function (calculate_erf). A whole BF16 tile goes to the BF16 kernel; any
/// other gets `clamp(P(x) / Q(x), -1, 1)` with x clamped to [-10, 10].
///
/// `approximation_mode` must be false: with it the C++ kernel takes the hardware's reciprocal estimate as it is,
/// and no launch of the test records what the compiler makes of that.
pub fn calculate(approximation_mode: bool, iterations: u32, is_fp32_dest_acc_en: bool) {
    llk_assert!(!approximation_mode);
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        calculate_bf16_tile();
        return;
    }
    for _ in 0..iterations {
        tti!(dst_load(2, 0));
        // sfpi's symmetric_clamp: |x| to LReg 0, the minimum of it and the bound (SFPSWAP's `b` takes the minimum),
        // and x's own sign back on it, which leaves the clamped x in LReg 2.
        tti!(SfpAbs { imm: 0, src: 2, dest: 0, mode: SFPABS_FLOAT });
        load_bf16!(1, CLAMP_BOUND);
        tti!(SfpSwap { a: 1, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_FROM_DEST });
        // piecewise_rational_eval: x*x, the two polynomials, and P times the reciprocal of Q.
        tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        rational_numer_denom();
        reciprocal();
        tti!(SfpMul { a: 1, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // SFPMUL's result is not there for the instruction right after it.
        tti!(SfpNop);
        // The fit overshoots 1 slightly in the tail: the maximum with -1 (SFPSWAP's `a` takes the maximum; a
        // constant LReg is not written), then the minimum with 1.
        tti!(SfpSwap { a: 0, b: LREG_NEG_ONE, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: LREG_ONE, b: 0, mode: SWAP_MIN_MAX });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// ErfBf16Config's polynomial of degree 7 in |x|, with every coefficient negated (kCoefficientBits with the sign
/// bit turned; the constant term is zero, read from its constant LReg): the kernel evaluates -P(|x|).
const NEG_C1: u32 = 0xbf90_4bb0; // -1.1273098
const NEG_C2: u32 = 0xbcec_eac4; // -0.0289205387
const NEG_C3: u32 = 0x3f00_7bba; // 0.501887918
const NEG_C4: u32 = 0xbe40_e7f0; // -0.188384771
const NEG_C5: u32 = 0xbc90_cff8; // -0.0176772922
const NEG_C6: u32 = 0x3ca6_e156; // 0.0203711204
const NEG_C7: u32 = 0xbb39_f45c; // -0.00283744093

/// One step of Horner's rule for a pair of vectors, with |x| in LReg 5 and 4 and the sums in LReg 2 and 0
/// (signed_abs_horner_pair): the coefficient is loaded once, into LReg 6, for both.
macro_rules! horner_pair {
    ($coefficient:expr) => {
        load_fp32!(6, $coefficient);
        tti!(SfpMad { a: 2, b: 5, c: 6, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
    };
}

/// LReg `$x`, a vector as loaded, takes its result from -P(|x|) in LReg `$negated` (signed_abs_nan_finish): the
/// maximum with -1, which bounds |erf| by 1 (SFPSWAP's `a` takes the maximum), rounded to the nearest BF16, under
/// x's own sign. The multiply-add by zero that ends it leaves a finite value as it is, a negative zero included,
/// and turns an infinity or a NaN into the positive NaN.
macro_rules! nan_finish {
    ($x:expr, $negated:expr) => {
        tti!(SfpSwap { a: $negated, b: LREG_NEG_ONE, mode: SWAP_MIN_MAX });
        // The float conversions take no second operand: the compiler fills `b` with LReg 9.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $negated,
            dest: $negated,
            mode: STOCH_FP32_TO_BF16
        });
        tti!(SfpSetSgn { imm: 0, src: $negated, dest: $x, mode: SETSGN_FROM_DEST });
        tti!(SfpMad { a: $x, b: LREG_ZERO, c: $x, dest: $x, mode: MAD_NONE });
    };
}

/// A whole BF16 tile (calculate_erf_bf16, around calculate_signed_abs_nan): two vectors at a time, sixteen times.
/// The polynomial's leading coefficient is in programmable constant 0 for the length of the call, and the
/// reciprocal's 2.0 goes back there at the end. The C++ kernel is unrolled by four pairs, and the compiler shortens
/// the copies with a replay record.
#[inline(never)]
fn calculate_bf16_tile() {
    const NEXT_PAIR: IncRwc = IncRwc { cr: 0, d: 4, b: 0, a: 0 };
    set_prgm_float(LREG_PRGM0, NEG_C7);
    for _ in 0..16 {
        tti!(dst_load(3, 0));
        tti!(dst_load(1, 1));
        tti!(SfpAbs { imm: 0, src: 3, dest: 5, mode: SFPABS_FLOAT });
        tti!(SfpAbs { imm: 0, src: 1, dest: 4, mode: SFPABS_FLOAT });
        // The first step starts both sums from the leading coefficient. Its own coefficient is in LReg 0, which the
        // second vector's sum then takes.
        load_fp32!(0, NEG_C6);
        tti!(SfpMad { a: LREG_PRGM0, b: 5, c: 0, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: LREG_PRGM0, b: 4, c: 0, dest: 0, mode: MAD_NONE });
        horner_pair!(NEG_C5);
        horner_pair!(NEG_C4);
        horner_pair!(NEG_C3);
        horner_pair!(NEG_C2);
        horner_pair!(NEG_C1);
        // The constant term is zero.
        tti!(SfpMad { a: 2, b: 5, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 4, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        nan_finish!(3, 2);
        nan_finish!(1, 0);
        tti!(dst_store(3, 0));
        tti!(dst_store(1, 1));
        tti!(NEXT_PAIR);
    }
    set_prgm_float(LREG_PRGM0, TWO);
}
