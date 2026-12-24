// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The modified Bessel function of the first kind of order one, of a float tile: ckernel_sfpu_i1.h, and for a
//! whole BF16 tile ckernel_sfpu_i1_bf16.h with its ckernel_sfpu_i1_bf16_exp_root.h,
//! ckernel_sfpu_i1_bf16_exp_root_core.h and ckernel_sfpu_i1_bf16_mirrored_terminals.h. The reciprocal and the
//! exponential the first of them calls are here with it, from ckernel_sfpu_recip.h and ckernel_sfpu_exp.h.
//!
//! i1 is odd, so both kernels work on `|x|` and put the sign back. Each has two forms of the function: one around
//! zero, `x` times a function of `x * x`, and for a larger `|x|` the asymptotic one,
//! `exp(|x|) / sqrt(|x|)` times a polynomial in `1 / |x|`. The reciprocal square root is a seed taken from the
//! bits of `|x|` (a constant less half of them) and refined.
//!
//! The C++ kernel of ckernel_sfpu_i1.h has a second set of polynomials and another exponential for a build with
//! INP_FLOAT32 defined. The test's build does not define it, and this is the kernel without it.
//!
//! Neither compiled kernel has an SFPNOP: where an instruction reads the result of the SFPMAD before it, Blackhole
//! holds it back a cycle by itself, and none of the readers it misses does so here.
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg 0, where both kernels have their result, rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with
/// `RoundMode::Nearest`). A float conversion does not read `b`; the compiler names the constant zero there.
const RESULT_TO_BF16: SfpStochRnd =
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 0, dest: 0, mode: STOCH_FP32_TO_BF16 };

/// A shift right by one bit, as SFPSHFT's 12-bit immediate; and one off the exponent, as SFPDIVP2's.
const RIGHT_1: u32 = (-1i32 as u32) & 0xfff;
const EXPONENT_DOWN_1: u32 = (-1i32 as u32) & 0xfff;

// What the two kernels share: 2.0, the constant of the reciprocal's Newton-Raphson steps; log2(e) = 1 / ln 2; the
// constant the reciprocal square root's seed is taken from, an integer; and the two constants of the seed's first
// refinement, `y * (C1 + c (C2 + c))` with `c = -x y^2`.
const TWO: u32 = 0x4000_0000; // 2.0
const LOG2_E: u32 = 0x3fb8_aa3b; // 1.4426950216293335
const RSQRT_SEED: u32 = 0x5f11_10a0;
const RSQRT_C1: u32 = 0x4012_14c9; // 2.2825186
const RSQRT_C2: u32 = 0x4010_3626; // 2.2533049

/// The row counters to zero, and unless `approximation_mode` the reciprocal's constant, 2.0, in Prgm0 (i1_init with
/// the sfpu_reciprocal_init of ckernel_sfpu_recip.h). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    if !approximation_mode {
        set_prgm_float(LREG_PRGM0, TWO);
    }
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_i1): the formats the whole-tile BF16 kernel is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// `iterations` vectors to `i1(x)` (calculate_i1). A whole tile of a 16-bit Dst the SFPU reads as BF16 goes to the
/// kernel fitted on BF16, unless `approximation_mode`; everything else to the kernel below, which with
/// `approximation_mode` leaves its reciprocal at the hardware's estimate.
#[inline(never)]
pub fn calculate(approximation_mode: bool, iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && !approximation_mode && iterations == 32 && bf16_dest() {
        calculate_bf16_tile();
        return;
    }
    calculate_vectors(approximation_mode, iterations);
}

// calculate_i1 --------------------------------------------------------------------------------------------------------

// The input's magnitude is clamped to MAX_INPUT (I1_MAX_INPUT), past which the exponential overflows; above
// THRESHOLD (I1_THRESHOLD) the asymptotic form replaces the rational one. Both as BF16.
const MAX_INPUT: u32 = 0x42b1; // 88.5
const THRESHOLD: u32 = 0x4120; // 10.0

// i1(x) = x N(t) / D(t) on |x| <= 10, with t = x^2, N = N0 + N1 t + N2 t^2 + N3 t^3 and D the same with D0 = 1.
const N3: u32 = 0x37a9_a5a2; // 2.0223499130e-05
const N2: u32 = 0x3ad3_5edb; // 1.6126291630e-03
const N1: u32 = 0x3d5f_3f29; // 5.4503594600e-02
const N0: u32 = 0x3eff_f67b; // 4.9992737740e-01
const D3: u32 = 0xb486_a060; // -2.5076132990e-07
const D2: u32 = 0x38d8_b66b; // 1.0333660750e-04
const D1: u32 = 0xbc85_0f2f; // -1.6242591070e-02

// -0.0 as BF16: what the reciprocal's Newton-Raphson steps add (the source's `- 0.0f`).
const NEG_ZERO: u32 = 0x8000;

// The exponential: the exponent's bias as BF16, and 2^f on [0, 1) as C0 + C1 g + C2 g^2 with g = f * 2^23
// (EXP_21F_BF16_C0 to C2).
const EXPONENT_BIAS: u32 = 0x42fe; // 127.0
const EXP_C2: u32 = 0x27ac_a418; // 4.791750143340323e-15
const EXP_C1: u32 = 0x33a8_5ada; // 7.839635491371155e-08
const EXP_C0: u32 = 0x3f80_3885; // 1.0017248

// The asymptotic form's polynomial in y = 1 / |x|: P0 + P1 y + .. + P5 y^5 on [1 / 88.5, 0.1].
const P5: u32 = 0xbeab_5b13; // -3.3467922914e-01
const P4: u32 = 0xbca1_c73c; // -1.9748322314e-02
const P3: u32 = 0xbd32_e421; // -4.3674591560e-02
const P2: u32 = 0xbd3f_1723; // -4.6652925320e-02
const P1: u32 = 0xbe19_320b; // -1.4960495444e-01
const P0: u32 = 0x3ecc_422a; // 3.9894228967e-01

/// calculate_i1's loop. LReg 3 holds `x`, clamped, for the whole of a vector, LReg 2 `|x|`, and LReg 0 the result:
/// the rational form in every lane, then the asymptotic form in the lanes where `|x| > 10`. The other LRegs are
/// temporaries.
fn calculate_vectors(approximation_mode: bool, iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(3, 0));
        // x = symmetric_clamp(x, 88.5): the smaller of |x| and 88.5 (SFPSWAP's `b` takes the minimum), with x's sign.
        tti!(SfpAbs { imm: 0, src: 3, dest: 0, mode: SFPABS_FLOAT });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: MAX_INPUT });
        tti!(SfpSwap { a: 1, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 3, mode: SETSGN_FROM_DEST });
        tti!(SfpAbs { imm: 0, src: 3, dest: 2, mode: SFPABS_FLOAT });
        // N(t) and D(t), then N(t) * x times the reciprocal of D(t). The compiler numbers the LRegs of the two
        // polynomials by what the reciprocal after them needs: sfpu_reciprocal<false> works from LReg 1 into LReg 4
        // (and the polynomials' `t` is in LReg 4), sfpu_reciprocal<true> is the estimate alone, in place in LReg 1
        // (and `t` is there).
        if approximation_mode {
            rational_parts::<1, 4>();
            tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            tti!(SfpARecip { src: 1, dest: 1, mode: RecipMode::Recip });
            tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        } else {
            rational_parts::<4, 1>();
            tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
            reciprocal();
            tti!(SfpMul { a: 0, b: 4, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        }
        // v_if (|x| > 10): the asymptotic form instead.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: THRESHOLD });
        tti!(SfpGt { imm: 0, src: 1, dest: 2, mode: SFPCMP_SET_CC });
        asymptotic();
        tti!(ALL_LANES);
        // The test's build has no INP_FLOAT32, so the result is rounded to BF16 whatever Dst's width.
        tti!(RESULT_TO_BF16);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// The two polynomials of the rational form, by Horner's rule (PolynomialEvaluator::eval): `t = x * x` from LReg 3
/// into `T`, N(t) into LReg 0 and D(t) into LReg 1. `D` holds N's coefficients as they are added and then D(t) up to
/// its last step; LReg 5 holds D's coefficients.
#[inline(always)]
fn rational_parts<const T: u32, const D: u32>() {
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: T, mode: MAD_NONE });
    load_fp32!(0, N3);
    load_fp32!(D, N2);
    tti!(SfpMad { a: T, b: 0, c: D, dest: 0, mode: MAD_NONE });
    load_fp32!(D, N1);
    tti!(SfpMad { a: T, b: 0, c: D, dest: 0, mode: MAD_NONE });
    load_fp32!(D, N0);
    tti!(SfpMad { a: T, b: 0, c: D, dest: 0, mode: MAD_NONE });
    load_fp32!(D, D3);
    load_fp32!(5, D2);
    tti!(SfpMad { a: T, b: D, c: 5, dest: D, mode: MAD_NONE });
    load_fp32!(5, D1);
    tti!(SfpMad { a: T, b: D, c: 5, dest: D, mode: MAD_NONE });
    // D0 is 1.0, read from its constant LReg.
    tti!(SfpMad { a: T, b: D, c: LREG_ONE, dest: 1, mode: MAD_NONE });
}

/// LReg 4 takes the reciprocal of LReg 1 (sfpu_reciprocal<false> of ckernel_sfpu_recip.h, which is
/// sfpu_reciprocal_iter<2>): the hardware's estimate `y`, and two Newton-Raphson steps `y = y * (2 - x * y)` with
/// the 2.0 `init` left in Prgm0. The second step is taken only where the first one's `t = x * y - 2` is negative:
/// for `x` zero or infinite `t` is a positive NaN, which does not compare as negative, and the estimate stands.
/// LReg 1, 5 and 6 are used on the way.
#[inline(always)]
fn reciprocal() {
    tti!(SfpARecip { src: 1, dest: 4, mode: RecipMode::Recip });
    // t = x * y - 2, then y1 = y * -t - 0.0.
    tti!(SfpMad { a: 1, b: 4, c: LREG_PRGM0, dest: 6, mode: MAD_NEGATE_C });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: 6, b: 4, c: 5, dest: 5, mode: MAD_NEGATE_A });
    // v_if (t < 0): the lanes where zero is above t.
    tti!(SfpGt { imm: 0, src: 6, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // The source's `t = x * y1 - 2` and `y = y1 * -t - 0.0`, with the negation folded into the first: -t.
    tti!(SfpMad { a: 1, b: 5, c: LREG_PRGM0, dest: 1, mode: MAD_NEGATE_A });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: NEG_ZERO });
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 4, mode: MAD_NONE });
    tti!(ALL_LANES);
}

/// LReg 4 takes `exp` of LReg 2 (_sfpu_exp_21f_bf16_unsafe_<true> of ckernel_sfpu_exp.h, with its
/// _float_to_int32_for_exp_21f_), for an argument whose `v / ln 2 + 127` is in [0, 256): the integer part of that is
/// the result's exponent field, and its fraction `f` gives the mantissa, as a polynomial for `2^f`. LReg 1, 5 and 6
/// are used on the way.
#[inline(always)]
fn exp_21f() {
    load_fp32!(1, LOG2_E);
    tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: EXPONENT_BIAS });
    tti!(SfpMad { a: 2, b: 1, c: 4, dest: 1, mode: MAD_NONE });
    // That sum times 2^23 as an integer: its mantissa with the hidden one, shifted left by its exponent.
    tti!(SfpExExp { imm: 0, src: 1, dest: 4, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 1, dest: 1, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 4, dest: 1, mode: SFPSHFT_NONE });
    // The integer's bits read as a float: the integer part is its exponent field, the fraction its mantissa.
    tti!(SfpExExp { imm: 0, src: 1, dest: 4, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpExMan { imm: 0, src: 1, dest: 1, mode: SFPEXMAN_PAD9 });
    tti!(SfpCast { src: 1, dest: 1, mode: SFPCAST_SM32_TO_FP32_RNE });
    // 2^f = C0 + g (C1 + g C2), which is in [1, 2), and the integer part as its exponent.
    load_fp32!(5, EXP_C2);
    load_fp32!(6, EXP_C1);
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 5, mode: MAD_NONE });
    load_fp32!(6, EXP_C0);
    tti!(SfpMad { a: 1, b: 5, c: 6, dest: 1, mode: MAD_NONE });
    tti!(SfpSetExp { imm: 0, src: 1, dest: 4, mode: SETEXP_NONE });
}

/// In the lanes enabled, LReg 0 takes `sign(x) exp(|x|) / sqrt(|x|) P(1 / |x|)` (calculate_i1_asymptotic_), from
/// `|x|` in LReg 2 and `x` in LReg 3. LReg 1, 2 and 4 to 7 are used on the way.
#[inline(always)]
fn asymptotic() {
    exp_21f();
    // The reciprocal square root's seed, y = the constant less half of |x|'s bits. sfpi loads the integer by its
    // bit pattern, as it does a float.
    tti!(SfpShft { imm: RIGHT_1, src: 2, dest: 1, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
    load_fp32!(5, RSQRT_SEED);
    tti!(SfpIAdd { imm: 0, src: 5, dest: 1, mode: IADD_SUB | IADD_CC_NONE });
    // c = -y * (|x| * y), then y = y * (C1 + c * (C2 + c)).
    tti!(SfpMul { a: 2, b: 1, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 5, c: LREG_ZERO, dest: 5, mode: MAD_NEGATE_A });
    load_fp32!(7, RSQRT_C1);
    load_fp32!(6, RSQRT_C2);
    tti!(SfpAdd { a: LREG_ONE, b: 6, c: 5, dest: 6, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 6, c: 7, dest: 5, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 5, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    // A Newton-Raphson step: c = 1 - y * (|x| * y), then y = c * (y / 2) + y, into LReg 2 in place of |x|.
    tti!(SfpMul { a: 2, b: 1, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 2, c: LREG_ONE, dest: 2, mode: MAD_NEGATE_A });
    tti!(SfpDivP2 { imm: EXPONENT_DOWN_1, src: 1, dest: 5, mode: SFPDIVP2_ADD });
    tti!(SfpMad { a: 2, b: 5, c: 1, dest: 2, mode: MAD_NONE });
    // 1 / |x| = y * y, and P of it, by Horner's rule.
    tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    load_fp32!(1, P5);
    load_fp32!(6, P4);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, P3);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, P2);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, P1);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 1, mode: MAD_NONE });
    load_fp32!(6, P0);
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 5, mode: MAD_NONE });
    // exp(|x|) * y * P.
    tti!(SfpMul { a: 4, b: 2, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    tti!(SfpMul { a: 4, b: 5, c: LREG_ZERO, dest: 4, mode: MAD_NONE });
    // copysgn(that, x): x into the result's lanes, then the product with the sign that is there.
    tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
    tti!(SfpSetSgn { imm: 0, src: 4, dest: 0, mode: SETSGN_FROM_DEST });
}

// calculate_i1_bf16 ---------------------------------------------------------------------------------------------------

// The values of I1Bf16Config, the kernel's description in ckernel_sfpu_i1_bf16.h. Its kRootC1 and kRootC2 are
// RSQRT_C1 and RSQRT_C2 above, and its kLog2E is LOG2_E.

// i1(x) = x (C0 + C1 t + .. + C4 t^4) with t = x^2, on |x| <= CORE_BOUNDARY (kCoreCoefficients, kCoreBoundary).
const CORE_C4: u32 = 0x35aa_f404; // 1.2737005e-06
const CORE_C3: u32 = 0x381e_2bd7; // 3.7710965e-05
const CORE_C2: u32 = 0x3b35_759a; // 2.7688504e-03
const CORE_C1: u32 = 0x3d7d_f36d; // 6.1999727e-02
const CORE_C0: u32 = 0x3f00_0d27; // 5.0020069e-01
const CORE_BOUNDARY: u32 = 0x40c0; // 6.0, as BF16

// Past the core, i1(x) = exp(|x|) / sqrt(|x|) (1 + CORRECTION_C1 / |x|) times a constant. The exponential is taken
// of |x| - 4 (kExponentShift): 127 - 4 log2(e) is what is added to |x| log2(e) (kBiasedOffset). The polynomial for
// its 2^f, f in [0, 1), is scaled to give the form's constant factor and the e^4 with it (kExpCoefficients).
const BIASED_OFFSET: u32 = 0x42f2_755c; // 121.22921753
const FRACTION_SCALE: u32 = 0x3400; // 2^-23, as BF16
const TILE_EXP_C2: u32 = 0x40e9_9381; // 7.2992558
const TILE_EXP_C1: u32 = 0x4165_bb4c; // 14.358227
const TILE_EXP_C0: u32 = 0x41ae_a390; // 21.829865
const CORRECTION_C1: u32 = 0xbeca_5b42; // -0.39522749 (kCorrectionCoefficients; its first is 1.0)
/// The exponent's bias taken off an integer, as SFPIADD's 12-bit immediate.
const MINUS_127: u32 = (-127i32 as u32) & 0xfff;

// From this magnitude on the result is an infinity (kFiniteTerminal, and the bounds of kDomainActions). As BF16,
// with the infinities and the NaN the kernel gives.
const FINITE_TERMINAL: u32 = 0x42b8; // 92.0
const NEG_FINITE_TERMINAL: u32 = 0xc2b8; // -92.0
const INFINITY: u32 = 0x7f80;
const NEG_INFINITY: u32 = 0xff80;
const NAN: u32 = 0x7fc0;

// The one magnitude that is answered by itself with its mantissa cleared: 0x00ff_0000, the largest BF16 with the
// lowest exponent of a normal number. It is found with kOriginShift, 126, added to its exponent: 1.9921875, as
// BF16 (kOriginScaledBits).
const ORIGIN_SHIFT: u32 = 126;
const ORIGIN_KEY: u32 = 0x3fff;

// The sign bit and the exponent's eight bits in the 16 bits a BF16 Dst holds for a value.
const SIGN_AND_EXPONENT: u32 = 0x80ff;

/// A whole BF16 tile (calculate_i1_bf16, around the calculate_exp_root of ckernel_sfpu_i1_bf16_exp_root.h): the 32
/// vectors by their index, the row counter left where it is. The seed constant of the reciprocal square root is in
/// Prgm0 for the length of the call, and the reciprocal's 2.0, which `init` put there, is back after it.
#[inline(never)]
fn calculate_bf16_tile() {
    set_prgm_float(LREG_PRGM0, RSQRT_SEED);
    for d in 0..32 {
        // x, kept in LReg 4 to the end; exp_root_eval's result is in LReg 0.
        push(dst_load(4, d));
        exp_root_eval();
        // The two records of kDomainActions, the second first (apply_raw_domain_records): +infinity where
        // x >= 92, then -infinity where x <= -92.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: INFINITY });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: FINITE_TERMINAL });
        tti!(SfpLe { imm: 0, src: 4, dest: 2, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: NEG_INFINITY });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: NEG_FINITE_TERMINAL });
        tti!(SfpLe { imm: 0, src: 2, dest: 4, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        // The vector again, as the 16 bits Dst holds: where the sign bit and all of the exponent's bits are set, a
        // negative infinity or a negative NaN, the result is +infinity (kLateNegativeNanClass) whatever the checks
        // before it gave. (bits ^ mask) & mask is zero there.
        push(SfpLoad { lreg: 1, format: SfpFormat::UInt16, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * d });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 2, dest: 1, mode: 0 });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpAnd { imm: 1, src: 2, dest: 1, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: INFINITY });
        tti!(ALL_LANES);
        tti!(RESULT_TO_BF16);
        push(dst_store(0, d));
    }
    set_prgm_float(LREG_PRGM0, TWO);
}

/// LReg 3 takes the reciprocal square root of the magnitude in LReg 1 (exp_root_rsqrt<Config> of
/// ckernel_sfpu_i1_bf16_exp_root_core.h): the seed, Prgm0 less half of the magnitude's bits, refined once. LReg 0,
/// 2 and 5 are used on the way.
#[inline(always)]
fn exp_root_rsqrt() {
    tti!(SfpShft { imm: RIGHT_1, src: 1, dest: 3, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
    tti!(SfpIAdd { imm: 0, src: LREG_PRGM0, dest: 3, mode: IADD_SUB | IADD_CC_NONE });
    // c = -y * (x * y), then y = y * (C1 + c * (C2 + c)).
    tti!(SfpMul { a: 1, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 3, b: 0, c: LREG_ZERO, dest: 2, mode: MAD_NEGATE_A });
    load_fp32!(0, RSQRT_C2);
    tti!(SfpAdd { a: LREG_ONE, b: 2, c: 0, dest: 0, mode: MAD_NONE });
    load_fp32!(5, RSQRT_C1);
    tti!(SfpMad { a: 2, b: 0, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 3, b: 0, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
    // v_if (x < 0.0): a NaN. The argument here is a magnitude, which is never below zero.
    tti!(SfpGt { imm: 0, src: 1, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: NAN });
    tti!(ALL_LANES);
}

/// LReg 0 takes the kernel's value for `x` in LReg 4, less what its callers' checks of the raw input replace
/// (exp_root_eval<Config> of ckernel_sfpu_i1_bf16_exp_root_core.h). LReg 1 holds `|x|` up to the last check;
/// LReg 2, 3 and 5 to 7 are used on the way.
#[inline(always)]
fn exp_root_eval() {
    tti!(SfpSetSgn { imm: 0, src: 4, dest: 1, mode: SETSGN_IMM });
    exp_root_rsqrt();
    // The core: |x| times the polynomial in |x|^2, by Horner's rule, into LReg 2.
    tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    load_fp32!(2, CORE_C4);
    load_fp32!(5, CORE_C3);
    tti!(SfpMad { a: 2, b: 0, c: 5, dest: 2, mode: MAD_NONE });
    load_fp32!(5, CORE_C2);
    tti!(SfpMad { a: 2, b: 0, c: 5, dest: 2, mode: MAD_NONE });
    load_fp32!(5, CORE_C1);
    tti!(SfpMad { a: 2, b: 0, c: 5, dest: 2, mode: MAD_NONE });
    load_fp32!(5, CORE_C0);
    tti!(SfpMad { a: 2, b: 0, c: 5, dest: 2, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    // The exponential of |x| - 4: (|x| - 4) log2(e) + 127 times 2^23 as an integer (its mantissa with the hidden
    // one, shifted left by its exponent), whose bits read as a float have the integer part as their exponent field
    // (into LReg 5) and the fraction as their mantissa (into LReg 0, as a float in [0, 1)).
    load_fp32!(0, LOG2_E);
    load_fp32!(5, BIASED_OFFSET);
    tti!(SfpMad { a: 1, b: 0, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpExExp { imm: 0, src: 0, dest: 5, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 5, dest: 0, mode: SFPSHFT_NONE });
    tti!(SfpExExp { imm: 0, src: 0, dest: 5, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD9 });
    tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMulI { imm: FRACTION_SCALE, dest: 0, mode: MAD_NONE });
    // The polynomial for 2^f, scaled.
    load_fp32!(6, TILE_EXP_C2);
    load_fp32!(7, TILE_EXP_C1);
    tti!(SfpMad { a: 6, b: 0, c: 7, dest: 6, mode: MAD_NONE });
    load_fp32!(7, TILE_EXP_C0);
    tti!(SfpMad { a: 6, b: 0, c: 7, dest: 0, mode: MAD_NONE });
    // With r the reciprocal square root: 1 / |x| = r * r, and the polynomial times r times (1 + C1 / |x|).
    tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    load_fp32!(3, CORRECTION_C1);
    tti!(SfpMul { a: 6, b: 3, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
    tti!(SfpMad { a: 3, b: 0, c: 0, dest: 0, mode: MAD_NONE });
    // Times 2^(the integer part): the two exponent fields added, less one bias, as that product's exponent.
    tti!(SfpExExp { imm: 0, src: 0, dest: 3, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 3, dest: 5, mode: IADD_CC_NONE });
    tti!(SfpIAdd { imm: MINUS_127, src: 5, dest: 5, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpSetExp { imm: 0, src: 0, dest: 5, mode: SETEXP_NONE });
    // v_if (|x| <= 6): the core instead.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: CORE_BOUNDARY });
    tti!(SfpLe { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 2, dest: 5, mode: MOV_NONE });
    tti!(ALL_LANES);
    // v_if (|x| >= 92): an infinity. The compiler moves the result to LReg 2 on the way, after the compare, so in
    // every lane.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: FINITE_TERMINAL });
    tti!(SfpLe { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 5, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: INFINITY });
    tti!(ALL_LANES);
    // copysgn(result, x): x into LReg 0, then the result with the sign that is there.
    tti!(SfpMov { src: 4, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
    // v_if (|x| with 126 added to its exponent == the key), as the two compares `key <= it` and `it <= key`: x
    // with its mantissa cleared.
    tti!(SfpDivP2 { imm: ORIGIN_SHIFT, src: 1, dest: 1, mode: SFPDIVP2_ADD });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: ORIGIN_KEY });
    tti!(SfpLe { imm: 0, src: 1, dest: 2, mode: SFPCMP_SET_CC });
    tti!(SfpLe { imm: 0, src: 2, dest: 1, mode: SFPCMP_SET_CC });
    tti!(SfpSetMan { imm: 0, src: 4, dest: 0, mode: SFPSETMAN_IMM });
    tti!(ALL_LANES);
}
