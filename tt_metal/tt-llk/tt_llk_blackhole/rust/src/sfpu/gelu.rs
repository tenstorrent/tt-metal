// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! GELU of a float tile, `x * Phi(x)` with Phi the standard normal distribution's CDF, and GELU's derivative
//! (ckernel_sfpu_gelu.h). GELU has the header's three forms: a six-segment table (the approximation mode), the erf
//! rational for a 32-bit Dst, and the piecewise CDF fitted to BF16 for a 16-bit one. The header's tanh forms are not
//! here.
//!
//! What the C++ kernels take from other headers is copied here, each copy local and marked, to merge with those
//! headers' kernels: the reciprocal of a vector (ckernel_sfpu_recip.h), the exponential's helpers and constants
//! (ckernel_sfpu_exp.h) and the rational's Horner scheme (ckernel_sfpu_piecewise_rational.h).
use super::*;
use crate::llk::kernels::math_common;

// BF16 immediates of SFPADDI, SFPMULI and the one-instruction SFPLOADI.
const BF16_HALF: u32 = 0x3f00; // 0.5
const BF16_NEG_HALF: u32 = 0xbf00; // -0.5
const BF16_NEG_ZERO: u32 = 0x8000; // -0.0
const BF16_10: u32 = 0x4120; // 10.0
const BF16_127: u32 = 0x42fe; // 127.0

// Copies from other headers -------------------------------------------------------------------------------------------

/// 2.0, the constant of a Newton-Raphson step of the reciprocal, `y * (2 - x * y)`.
const TWO: u32 = 0x4000_0000;

/// The constant `reciprocal_iter_1!` and `reciprocal_iter_2!` read, 2.0 in programmable constant 0
/// (sfpu_reciprocal_init<false> in ckernel_sfpu_recip.h; a copy).
#[inline(always)]
fn reciprocal_init() {
    set_prgm_float(LREG_PRGM0, TWO);
}

/// LReg `$y` takes the reciprocal of LReg `$x`: SFPARECIP's approximation, improved by one Newton-Raphson step
/// (sfpu_reciprocal_iter<1> in ckernel_sfpu_recip.h; a copy, with its registers as arguments). LReg `$x` does not
/// keep the input, and LReg `$tmp` is used on the way. Needs `reciprocal_init`.
///
/// The step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where
/// the input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the approximation.
/// The function's `v_if` is a push and a pop of the lane flags here, as its callers are inside a `v_if` of their own.
macro_rules! reciprocal_iter_1 {
    ($x:expr, $y:expr, $tmp:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        // t, in the input's LReg.
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_C });
        // v_if(t < 0), as 0 > t.
        tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
        tti!(SfpGt { imm: 0, src: $x, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: $tmp, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $x, b: $y, c: $tmp, dest: $y, mode: MAD_NEGATE_A });
        tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
    };
}

/// The same with two Newton-Raphson steps (sfpu_reciprocal_iter<2>, which is also sfpu_reciprocal<false>; a copy,
/// with its registers as arguments): the first `t` goes to LReg `$t` and the first step's result to LReg `$y1`.
macro_rules! reciprocal_iter_2 {
    ($x:expr, $y:expr, $t:expr, $y1:expr) => {
        tti!(SfpARecip { src: $x, dest: $y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $x, b: $y, c: LREG_PRGM0, dest: $t, mode: MAD_NEGATE_C });
        // y1 = y * -t - 0.0, in every lane: the -0.0 is loaded into the LReg the result takes.
        tti!(SfpLoadI { lreg: $y1, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $t, b: $y, c: $y1, dest: $y1, mode: MAD_NEGATE_A });
        // v_if(t < 0), as 0 > t.
        tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
        tti!(SfpGt { imm: 0, src: $t, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // The second step's -t, as 2 - x * y1, in the input's LReg.
        tti!(SfpMad { a: $x, b: $y1, c: LREG_PRGM0, dest: $x, mode: MAD_NEGATE_A });
        // y = y1 * -t - 0.0, the -0.0 in the LReg the first t leaves free.
        tti!(SfpLoadI { lreg: $t, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $y1, b: $x, c: $t, dest: $y, mode: MAD_NONE });
        tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
    };
}

// Copies from ckernel_sfpu_exp.h: the polynomial for 2^x on a fraction scaled to [0, 2^23), c0 to c2 (EXP_21F_C0 to
// C2), and the constant of _sfpu_round_to_nearest_int32_, 2^23 + 2^22, as BF16 and negated.
const EXP_21F_C0: u32 = 0x3f80_3885; // 1.0017248
const EXP_21F_C1: u32 = 0x33a8_5ada; // 7.839635491371155e-08
const EXP_21F_C2: u32 = 0x27ac_a418; // 4.791750143340323e-15
const BF16_C231: u32 = 0x4b40; // 12582912.0
const BF16_NEG_C231: u32 = 0xcb40; // -12582912.0

// GELU ----------------------------------------------------------------------------------------------------------------

// The table of the approximation mode (gelu_init): `|x|` breakpoints 0.5, 1, 1.5, 2 and 3, each segment a slope and an
// intercept in the table's FP16, two segments to an LReg with the first in the low half. A zero is written 0x7c00.
const LUT_SLOPES_01: u32 = 0x37e7_322b; // 0.1928, 0.4939
const LUT_INTERCEPTS_01: u32 = 0xb122_86d8; // -0.00010443, -0.1604
const LUT_SLOPES_23: u32 = 0x38e1_38f3; // 0.6188, 0.6099
const LUT_INTERCEPTS_23: u32 = 0xb437_b479; // -0.2795, -0.2635
const LUT_SLOPES_45: u32 = 0x3800_3852; // 0.5402, 0.5
const LUT_INTERCEPTS_45: u32 = 0x7c00_afa4; // -0.1194, 0.0

/// The x at and below which GELU is zero in both accurate forms (GELU_SAT): the first x where libm's erff is -1.0.
const GELU_SAT: u32 = 0xc0b1_5cef; // -5.54259443

// The 32-bit form: 1/sqrt(2), and erf as a rational, the numerator's odd coefficients (GELU_ERF_NUM, c1 to c15) and
// the denominator's even ones (GELU_ERF_DEN, c2 to c16; its c0 is 1.0).
const INV_SQRT2: u32 = 0x3f35_04f3; // 0.7071067811865475
const ERF_NUM_1: u32 = 0x3f90_6eba; // 1.1283791065e+00
const ERF_NUM_3: u32 = 0x3e5b_edcd; // 2.1477432549e-01
const ERF_NUM_5: u32 = 0x3d7e_7fa1; // 6.2133435160e-02
const ERF_NUM_7: u32 = 0x3bb8_4182; // 5.6230435148e-03
const ERF_NUM_9: u32 = 0x3a20_b676; // 6.1307044234e-04
const ERF_NUM_11: u32 = 0x3794_4be8; // 1.7678321456e-05
const ERF_NUM_13: u32 = 0x32eb_3b7a; // 2.7384647439e-08
const ERF_NUM_15: u32 = 0xaf9d_680c; // -2.8632063387e-10
const ERF_DEN_2: u32 = 0x3f06_0f6b; // 5.2367275953e-01
const ERF_DEN_4: u32 = 0x3e04_ba56; // 1.2961706519e-01
const ERF_DEN_6: u32 = 0x3ca0_e975; // 1.9642570987e-02
const ERF_DEN_8: u32 = 0x3b00_1800; // 1.9545555115e-03
const ERF_DEN_10: u32 = 0x390a_3143; // 1.3179056987e-04
const ERF_DEN_12: u32 = 0x35b0_94db; // 1.3156344494e-06
const ERF_DEN_14: u32 = 0xb171_9360; // -3.5153888689e-09
const ERF_DEN_16: u32 = 0xacec_f824; // -6.7350725691e-12
/// Half an ULP at 1.0 (HALF_ULP_AT_1), as BF16: what x is multiplied with where the rational gives erf as -1.0.
const BF16_HALF_ULP_AT_1: u32 = 0x3300; // 2^-25

// The 16-bit form: -0.5/ln2, which takes -x^2/2 to exp_21f's scale; the odd polynomial of the CDF on
// [-3.125, 2.78125), `Phi(x) = 0.5 + x * p(x^2)`, c1 to c13; and the cubic that corrects `exp(-x^2/2)` to
// `0.5 * erfc(|x| / sqrt(2))` below it, c0 to c3.
const GELU_NEG_HALF_ONE_LN2: u32 = 0xbf38_aa3b; // -0.72134752044
const GELU_CDF_CORE_C1: u32 = 0x3ecc_422a; // 3.9894227818e-01
const GELU_CDF_CORE_C3: u32 = 0xbd87_e84c; // -6.6361041488e-02
const GELU_CDF_CORE_C5: u32 = 0x3c20_1ac3; // 9.7720050615e-03
const GELU_CDF_CORE_C7: u32 = 0xba8c_7afe; // -1.0717806322e-03
const GELU_CDF_CORE_C9: u32 = 0x38ab_9292; // 8.1812159812e-05
const GELU_CDF_CORE_C11: u32 = 0xb67f_907a; // -3.8082057209e-06
const GELU_CDF_CORE_C13: u32 = 0x33ab_6a49; // 7.9821413868e-08
const GELU_HCORR_C0: u32 = 0x3e9b_7e8e; // 3.0369991064e-01
const GELU_HCORR_C1: u32 = 0x3dc3_6818; // 9.5413386822e-02
const GELU_HCORR_C2: u32 = 0x3c62_4345; // 1.3809983619e-02
const GELU_HCORR_C3: u32 = 0x3a47_1981; // 7.5950479368e-04
// Its bounds and its rounding constant (ROUND_TO_GRID), as BF16.
const BF16_NEG_3_125: u32 = 0xc048; // -3.125
const BF16_2_78125: u32 = 0x4032; // 2.78125
const BF16_ROUND_TO_GRID: u32 = 0x3ec0; // 0.375
const BF16_NEG_ROUND_TO_GRID: u32 = 0xbec0; // -0.375

/// The row counters to zero, and what `calculate` with the same arguments reads (gelu_init): in the approximation
/// mode 0.5 in programmable constant 0 and the table, slopes in LReg 0 to 2 and intercepts in LReg 4 to 6, which
/// must hold until the last `calculate`; else for a 32-bit Dst the reciprocal's constant, and for a 16-bit one the
/// two lower coefficients of exp_21f's polynomial in programmable constants 1 and 2. Follows the frame's `init`.
pub fn init(approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if approximation_mode {
        set_prgm_float(LREG_PRGM0, BF16_HALF << 16);
        load_bits!(0, LUT_SLOPES_01);
        load_bits!(4, LUT_INTERCEPTS_01);
        load_bits!(1, LUT_SLOPES_23);
        load_bits!(5, LUT_INTERCEPTS_23);
        load_bits!(2, LUT_SLOPES_45);
        load_bits!(6, LUT_INTERCEPTS_45);
    } else if is_fp32_dest_acc_en {
        reciprocal_init();
    } else {
        set_prgm_float(LREG_PRGM1, EXP_21F_C0);
        set_prgm_float(LREG_PRGM2, EXP_21F_C1);
    }
}

/// `iterations` vectors to `0.5 * x + lut(x)`, with the table of `init`'s approximation mode (calculate_gelu_appx).
pub fn calculate_appx(iterations: u32) {
    for _ in 0..iterations {
        // The lookup reads LReg 3; its result takes the segment's own sign (LutSign::Update).
        tti!(dst_load(3, 0));
        tti!(SfpLutFp32 { dest: 7, mode: SFPLUTFP32_FP16_6ENTRY_TABLE1 });
        // in * half + result
        tti!(SfpMad { a: 3, b: LREG_PRGM0, c: 7, dest: 3, mode: MAD_NONE });
        tti!(dst_store(3, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors to their GELU (calculate_gelu), in the form `init` was called for: the table in the
/// approximation mode, else the erf rational for a 32-bit Dst and the piecewise CDF, rounded to BF16, for a 16-bit
/// one.
pub fn calculate(approximation_mode: bool, is_fp32_dest_acc_en: bool, iterations: u32) {
    if approximation_mode {
        calculate_appx(iterations);
    } else if is_fp32_dest_acc_en {
        calculate_fp32(iterations);
    } else {
        calculate_bf16(iterations);
    }
}

/// The erf rational's numerator in LReg 0 and its denominator in LReg 4, for `scaled` in LReg 3 and its square in
/// LReg 6 (piecewise_rational_eval_parity_numer_denom<16, 16> in ckernel_sfpu_piecewise_rational.h on GELU_ERF_NUM
/// and GELU_ERF_DEN; a copy of that function for these two polynomials). Both are Horner's scheme in the square, a
/// step of one and then a step of the other; the numerator, odd, is multiplied with `scaled` at the end. LReg 5 is
/// used on the way.
#[inline(always)]
fn erf_numer_denom() {
    // The numerator starts in LReg 5 and the denominator in LReg 0; the coefficients pass through LReg 4.
    load_bits!(5, ERF_NUM_15);
    load_bits!(0, ERF_DEN_16);
    // The denominator has a step more than the numerator: it goes first.
    load_bits!(4, ERF_DEN_14);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_13);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    load_bits!(4, ERF_DEN_12);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_11);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    load_bits!(4, ERF_DEN_10);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_9);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    load_bits!(4, ERF_DEN_8);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_7);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    load_bits!(4, ERF_DEN_6);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_5);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    load_bits!(4, ERF_DEN_4);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 0, mode: MAD_NONE });
    load_bits!(4, ERF_NUM_3);
    tti!(SfpMad { a: 5, b: 6, c: 4, dest: 5, mode: MAD_NONE });
    // The denominator moves to its coefficient's LReg, which leaves LReg 0 to the numerator's last coefficient
    // and to the numerator.
    load_bits!(4, ERF_DEN_2);
    tti!(SfpMad { a: 0, b: 6, c: 4, dest: 4, mode: MAD_NONE });
    load_bits!(0, ERF_NUM_1);
    tti!(SfpMad { a: 5, b: 6, c: 0, dest: 0, mode: MAD_NONE });
    // The denominator's c0 is 1.0: the constant LReg.
    tti!(SfpMad { a: 4, b: 6, c: LREG_ONE, dest: 4, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
}

/// The 32-bit form of `calculate`: `x * (0.5 + 0.5 * erf(x / sqrt(2)))` with erf from its rational, zero at and
/// below `GELU_SAT`, and a NaN kept.
fn calculate_fp32(iterations: u32) {
    for _ in 0..iterations {
        // x, in LReg 2.
        tti!(dst_load(2, 0));
        // result = x - x, in LReg 1: zero, or a NaN for a NaN; it stays where the v_if below fails. The subtraction
        // is an SFPADD with its product, 1.0 * x, negated.
        tti!(SfpAdd { a: LREG_ONE, b: 2, c: 2, dest: 1, mode: MAD_NEGATE_A });
        // v_if(x > GELU_SAT)
        load_bits!(0, GELU_SAT);
        tti!(SfpGt { imm: 0, src: 0, dest: 2, mode: SFPCMP_SET_CC });
        // scaled = min(x * INV_SQRT2, 10.0), in LReg 3: SFPSWAP's `b` takes the minimum.
        load_bits!(3, INV_SQRT2);
        tti!(SfpMul { a: 2, b: 3, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_10 });
        tti!(SfpSwap { a: 0, b: 3, mode: SWAP_MIN_MAX });
        // x2 = scaled * scaled, in LReg 6.
        tti!(SfpMul { a: 3, b: 3, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
        // erf_n in LReg 0, erf_d in LReg 4, and 1 / erf_d in LReg 3.
        erf_numer_denom();
        reciprocal_iter_2!(4, 3, 6, 5);
        // erf_val = clamp(erf_n / erf_d, -1.0, 1.0), in LReg 0.
        tti!(SfpMul { a: 0, b: 3, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // SFPMUL's result is not there for the SFPSWAP right after it.
        tti!(SfpNop);
        // The maximum with -1.0 (SFPSWAP's `a` takes it; a constant LReg is not written), then the minimum with 1.0.
        tti!(SfpSwap { a: 0, b: LREG_NEG_ONE, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: LREG_ONE, b: 0, mode: SWAP_MIN_MAX });
        // result = x * (0.5 + 0.5 * erf_val): each 0.5 is loaded.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpMad { a: 0, b: 3, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpMul { a: 2, b: 3, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        // v_if(erf_val == -1.0), as -1.0 <= erf_val and erf_val <= -1.0. The compares narrow the outer v_if's lanes
        // in place: nothing of the outer one follows the inner v_endif, so the flags are not pushed.
        tti!(SfpLe { imm: 0, src: 0, dest: LREG_NEG_ONE, mode: SFPCMP_SET_CC });
        tti!(SfpLe { imm: 0, src: LREG_NEG_ONE, dest: 0, mode: SFPCMP_SET_CC });
        // The result moves to LReg 0 in every lane; in the narrowed lanes it becomes x * HALF_ULP_AT_1.
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
        tti!(SfpMulI { imm: BF16_HALF_ULP_AT_1, dest: 0, mode: MAD_NONE });
        // Both v_endif as one.
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// The LRegs the compiler holds the values of a vector of the 16-bit form in, a field for each value; values whose
/// lives do not overlap share an LReg. The instructions of a vector are the same wherever it is in a call, the
/// LRegs are not: see the three tables.
#[derive(Clone, Copy)]
struct PiecewiseLRegs {
    x: u32,
    /// `x * x`.
    x2: u32,
    // The three constants loaded before the first vector: -0.5/ln2 and the CDF polynomial's two highest coefficients.
    neg_half_one_ln2: u32,
    cdf13: u32,
    cdf11: u32,
    /// `GELU_SAT`, for the first compare.
    saturation: u32,
    /// `x2 * neg_half_one_ln2 + 127`.
    xlog2: u32,
    /// xlog2's exponent, then z's: the exponential part.
    exponent: u32,
    /// 127.0; then z, xlog2 as an integer scaled by 2^23; then exp_21f's c2 and its polynomial's inner step.
    z: u32,
    /// The fractional part: z's mantissa as a float, then the polynomial of it.
    frac: u32,
    /// `setexp(frac, exponential part)`: `exp(-x^2 / 2)`.
    exp_val: u32,
    /// The correction cubic of x, by Horner's scheme.
    h: u32,
    /// Its coefficients, then the rounding constant.
    h_coefficient: u32,
    /// `exp_val * h`, rounded to the grid: Hs.
    hs: u32,
    result: u32,
    /// -3.125 and 2.78125, for the second and third compares.
    bound: u32,
    /// The CDF's odd polynomial of x2, by Horner's scheme.
    odd_poly: u32,
    /// Its coefficients from c9 down.
    cdf_coefficient: u32,
    /// The odd polynomial's last step, then `0.5 + x * odd_poly`: phi.
    phi: u32,
    /// 0.5.
    half: u32,
}

/// A vector of a call that is a loop in the C++ kernel: more than eight iterations, which the compiler unrolls by
/// eight into eight vectors alike.
const IN_LOOP: PiecewiseLRegs = PiecewiseLRegs {
    x: 2,
    x2: 6,
    neg_half_one_ln2: 5,
    cdf13: 4,
    cdf11: 3,
    saturation: 0,
    xlog2: 1,
    exponent: 7,
    z: 1,
    frac: 0,
    exp_val: 7,
    h: 0,
    h_coefficient: 1,
    hs: 7,
    result: 1,
    bound: 0,
    odd_poly: 0,
    cdf_coefficient: 7,
    phi: 0,
    half: 6,
};

/// A vector of a call the compiler unrolls into straight code: up to eight iterations. All but the last.
const UNROLLED: PiecewiseLRegs = PiecewiseLRegs {
    x: 3,
    x2: 6,
    neg_half_one_ln2: 0,
    cdf13: 4,
    cdf11: 5,
    saturation: 1,
    xlog2: 2,
    exponent: 7,
    z: 2,
    frac: 1,
    exp_val: 7,
    h: 1,
    h_coefficient: 2,
    hs: 7,
    result: 2,
    bound: 1,
    odd_poly: 1,
    cdf_coefficient: 7,
    phi: 1,
    half: 6,
};

/// The last vector of such a call. Nothing reads the three constants after it, so an LReg of theirs takes another
/// value once its constant has been read.
const UNROLLED_LAST: PiecewiseLRegs = PiecewiseLRegs {
    x: 1,
    x2: 2,
    neg_half_one_ln2: 0,
    cdf13: 4,
    cdf11: 5,
    saturation: 3,
    xlog2: 0,
    exponent: 6,
    z: 3,
    frac: 0,
    exp_val: 3,
    h: 0,
    h_coefficient: 6,
    hs: 0,
    result: 3,
    bound: 0,
    odd_poly: 0,
    cdf_coefficient: 4,
    phi: 2,
    half: 0,
};

/// The three constants a call of the 16-bit form keeps in LRegs, into the LRegs of the table `$lregs`.
macro_rules! load_piecewise_constants {
    ($lregs:expr) => {
        load_bits!($lregs.neg_half_one_ln2, GELU_NEG_HALF_ONE_LN2);
        load_bits!($lregs.cdf13, GELU_CDF_CORE_C13);
        load_bits!($lregs.cdf11, GELU_CDF_CORE_C11);
    };
}

/// A vector of the 16-bit form, with the LRegs of the table `$lregs` (calculate_gelu's loop body:
/// calculate_gelu_piecewise, and the rounding to BF16). The result is zero at and below `GELU_SAT`; above it
/// `x * Hs`, with Hs the corrected `exp(-x^2 / 2)` rounded to a multiple of 2^-25; from -3.125 `x * Phi(x)` with
/// the CDF's polynomial; and from 2.78125 x. Each region's compare narrows the lanes of the one before.
macro_rules! piecewise_vector {
    ($lregs:expr) => {{
        const R: PiecewiseLRegs = $lregs;
        tti!(dst_load(R.x, 0));
        tti!(SfpMul { a: R.x, b: R.x, c: LREG_ZERO, dest: R.x2, mode: MAD_NONE });
        // v_if(x > -5.54259443)
        load_bits!(R.saturation, GELU_SAT);
        tti!(SfpGt { imm: 0, src: R.saturation, dest: R.x, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: R.z, format: ImmFormat::Bf16, imm: BF16_127 });
        tti!(SfpMad { a: R.x2, b: R.neg_half_one_ln2, c: R.z, dest: R.xlog2, mode: MAD_NONE });
        // z = _float_to_int32_for_exp_21f_(xlog2) (ckernel_sfpu_exp.h; a copy): the mantissa with its hidden bit,
        // shifted left by the exponent.
        tti!(SfpExExp { imm: 0, src: R.xlog2, dest: R.exponent, mode: SFPEXEXP_DEBIAS });
        tti!(SfpExMan { imm: 0, src: R.xlog2, dest: R.z, mode: SFPEXMAN_PAD8 });
        tti!(SfpShft { imm: 0, src: R.exponent, dest: R.z, mode: SFPSHFT_NONE });
        // The exponential part, z's exponent as the float holds it, and the fractional part, z's 23 mantissa bits
        // as a float.
        tti!(SfpExExp { imm: 0, src: R.z, dest: R.exponent, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpExMan { imm: 0, src: R.z, dest: R.frac, mode: SFPEXMAN_PAD9 });
        tti!(SfpCast { src: R.frac, dest: R.frac, mode: SFPCAST_SM32_TO_FP32_RNE });
        // frac = c0 + frac * (c1 + frac * c2), c0 and c1 from `init`'s programmable constants.
        load_bits!(R.z, EXP_21F_C2);
        tti!(SfpMad { a: R.frac, b: R.z, c: LREG_PRGM2, dest: R.z, mode: MAD_NONE });
        tti!(SfpMad { a: R.frac, b: R.z, c: LREG_PRGM1, dest: R.frac, mode: MAD_NONE });
        // exp_val = setexp(frac, exponential part): SFPSETEXP takes the exponent from its `dest`, so the
        // exponential part is copied first where exp_val has an LReg of its own.
        if R.exp_val != R.exponent {
            tti!(SfpMov { src: R.exponent, dest: R.exp_val, mode: MOV_ALL_LANES });
        }
        tti!(SfpSetExp { imm: 0, src: R.frac, dest: R.exp_val, mode: SETEXP_NONE });
        // The correction, c0 + x * (c1 + x * (c2 + x * c3)).
        load_bits!(R.h, GELU_HCORR_C3);
        load_bits!(R.h_coefficient, GELU_HCORR_C2);
        tti!(SfpMad { a: R.x, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_HCORR_C1);
        tti!(SfpMad { a: R.x, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_HCORR_C0);
        tti!(SfpMad { a: R.x, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        // Hs = (exp_val * h + ROUND_TO_GRID) - ROUND_TO_GRID
        tti!(SfpLoadI { lreg: R.h_coefficient, format: ImmFormat::Bf16, imm: BF16_ROUND_TO_GRID });
        tti!(SfpMad { a: R.exp_val, b: R.h, c: R.h_coefficient, dest: R.hs, mode: MAD_NONE });
        tti!(SfpAddI { imm: BF16_NEG_ROUND_TO_GRID, dest: R.hs, mode: MAD_NONE });
        // result = 0.0 in every lane, whatever the flags: it is first written here. Then x * Hs in the v_if's.
        tti!(SfpMov { src: LREG_ZERO, dest: R.result, mode: MOV_ALL_LANES });
        tti!(SfpMul { a: R.x, b: R.hs, c: LREG_ZERO, dest: R.result, mode: MAD_NONE });
        // v_and(x >= -3.125), as -3.125 <= x.
        tti!(SfpLoadI { lreg: R.bound, format: ImmFormat::Bf16, imm: BF16_NEG_3_125 });
        tti!(SfpLe { imm: 0, src: R.x, dest: R.bound, mode: SFPCMP_SET_CC });
        // odd_poly = c1 + x2 * (c3 + .. + x2 * (c11 + x2 * c13)); its last step goes to phi's LReg.
        tti!(SfpMad { a: R.x2, b: R.cdf13, c: R.cdf11, dest: R.odd_poly, mode: MAD_NONE });
        load_bits!(R.cdf_coefficient, GELU_CDF_CORE_C9);
        tti!(SfpMad { a: R.x2, b: R.odd_poly, c: R.cdf_coefficient, dest: R.odd_poly, mode: MAD_NONE });
        load_bits!(R.cdf_coefficient, GELU_CDF_CORE_C7);
        tti!(SfpMad { a: R.x2, b: R.odd_poly, c: R.cdf_coefficient, dest: R.odd_poly, mode: MAD_NONE });
        load_bits!(R.cdf_coefficient, GELU_CDF_CORE_C5);
        tti!(SfpMad { a: R.x2, b: R.odd_poly, c: R.cdf_coefficient, dest: R.odd_poly, mode: MAD_NONE });
        load_bits!(R.cdf_coefficient, GELU_CDF_CORE_C3);
        tti!(SfpMad { a: R.x2, b: R.odd_poly, c: R.cdf_coefficient, dest: R.odd_poly, mode: MAD_NONE });
        load_bits!(R.cdf_coefficient, GELU_CDF_CORE_C1);
        tti!(SfpMad { a: R.x2, b: R.odd_poly, c: R.cdf_coefficient, dest: R.phi, mode: MAD_NONE });
        // phi = 0.5 + x * odd_poly; result = x * phi
        tti!(SfpLoadI { lreg: R.half, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpMad { a: R.x, b: R.phi, c: R.half, dest: R.phi, mode: MAD_NONE });
        tti!(SfpMul { a: R.x, b: R.phi, c: LREG_ZERO, dest: R.result, mode: MAD_NONE });
        // v_and(x >= 2.78125), as 2.78125 <= x: result = x.
        tti!(SfpLoadI { lreg: R.bound, format: ImmFormat::Bf16, imm: BF16_2_78125 });
        tti!(SfpLe { imm: 0, src: R.x, dest: R.bound, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: R.x, dest: R.result, mode: MOV_NONE });
        tti!(ALL_LANES);
        // To BF16, round to nearest: the store truncates. The conversion has no second operand; the compiler
        // fills `b` with 9.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: R.result,
            dest: R.result,
            mode: STOCH_FP32_TO_BF16
        });
        tti!(dst_store(R.result, 0));
        tti!(NEXT_VECTOR);
    }};
}

/// The 16-bit form of `calculate`. The C++ kernel's loop is unrolled by eight, and the compiler's choice of LRegs
/// follows from it: a call of up to eight iterations becomes straight code, whose last vector differs from the
/// others. The launches recorded have 32 iterations and 8; other counts follow the nearer of the two.
fn calculate_bf16(iterations: u32) {
    if iterations > 8 {
        load_piecewise_constants!(IN_LOOP);
        for _ in 0..iterations {
            piecewise_vector!(IN_LOOP);
        }
    } else {
        load_piecewise_constants!(UNROLLED);
        for _ in 1..iterations {
            piecewise_vector!(UNROLLED);
        }
        if iterations != 0 {
            piecewise_vector!(UNROLLED_LAST);
        }
    }
}

// GELU's derivative ---------------------------------------------------------------------------------------------------

/// The x from which the derivative is 1.0 (GELU_DERIV_SAT_ONE), and its negative.
const GELU_DERIV_SAT_ONE: u32 = 0x404b_0069; // 3.1719
const NEG_GELU_DERIV_SAT_ONE: u32 = 0xc04b_0069; // -3.1719
// The other two bounds, as BF16.
const BF16_NEG_3: u32 = 0xc040; // -3.0
const BF16_NEG_13_375: u32 = 0xc156; // -13.375

// The derivative on [-3, 3.1719) as `0.5 + x * h(x^2)`: h's coefficients, c0 to c8.
const GELU_DERIV_H0: u32 = 0x3f4c_4211; // 7.9788309336e-01
const GELU_DERIV_H1: u32 = 0xbe88_28b4; // -2.6593554020e-01
const GELU_DERIV_H2: u32 = 0x3d74_cd60; // 5.9766173363e-02
const GELU_DERIV_H3: u32 = 0xbc1a_3e0f; // -9.4142099842e-03
const GELU_DERIV_H4: u32 = 0x3a90_fbdc; // 1.1061388068e-03
const GELU_DERIV_H5: u32 = 0xb8cc_5d51; // -9.7448595625e-05
const GELU_DERIV_H6: u32 = 0x36cc_6b26; // 6.0921474869e-06
const GELU_DERIV_H7: u32 = 0xb47f_2a12; // -2.3764030743e-07
const GELU_DERIV_H8: u32 = 0x3192_d618; // 4.2734988881e-09

// The tail below -3: 1/sqrt(2 pi); and for `x * exp(t)`, 1/ln2, -ln2 in two parts, and exp's Taylor coefficients c3
// to c5 (c0 and c1 are 1.0, c2 is 0.5).
const INV_SQRT_2PI: u32 = 0x3ecc_422a; // 0.3989422804014327
const INV_LN2: u32 = 0x3fb8_aa3b; // 1.4426950408889634
const LN2_HI: u32 = 0xbf31_7000; // -0.693115234375
const LN2_LO: u32 = 0xb805_fdf4; // -3.19461832987e-05
const EXP_TAYLOR_C3: u32 = 0x3e2a_aaab; // 0.166666667
const EXP_TAYLOR_C4: u32 = 0x3d2a_aaab; // 0.0416666667
const EXP_TAYLOR_C5: u32 = 0x3c08_8889; // 0.00833333333

/// LReg `$x_exp` takes `x * exp(t)`, for x in LReg `$x` and `t = -x^2 / 2` in LReg `$t`, on the derivative's tail
/// (x_times_exp_negative_tail): `t = k * ln2 + r` with k the integer nearest to `t / ln2`, `exp(r)` from its Taylor
/// polynomial, and x times the polynomial scaled by 2^k through its exponent, which makes zero of an exponent that
/// would not be positive. None of the LRegs named keeps its value; `$x_exp` is `$x` or `$r`.
macro_rules! x_times_exp_negative_tail {
    (x: $x:expr, t: $t:expr, r: $r:expr, k_int: $k_int:expr, k: $k:expr, x_exp: $x_exp:expr) => {
        // z = t * INV_LN2 and k = _sfpu_round_to_nearest_int32_(z, k_int) (ckernel_sfpu_exp.h; a copy): the
        // function's tmp = z + c231 is one SFPMAD with the product, k is tmp - c231 as floats, and k_int the
        // difference of the two as integers (SFPIADD's subtraction is `src - dest`).
        load_bits!($r, INV_LN2);
        tti!(SfpLoadI { lreg: $k_int, format: ImmFormat::Bf16, imm: BF16_C231 });
        tti!(SfpMad { a: $t, b: $r, c: $k_int, dest: $r, mode: MAD_NONE });
        tti!(SfpMov { src: $r, dest: $k, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: BF16_NEG_C231, dest: $k, mode: MAD_NONE });
        tti!(SfpIAdd { imm: 0, src: $r, dest: $k_int, mode: IADD_SUB | IADD_CC_NONE });
        // r = k * LN2_HI + t, then r = k * LN2_LO + r, which takes k's LReg.
        load_bits!($r, LN2_HI);
        tti!(SfpMad { a: $k, b: $r, c: $t, dest: $r, mode: MAD_NONE });
        load_bits!($t, LN2_LO);
        tti!(SfpMad { a: $k, b: $t, c: $r, dest: $k, mode: MAD_NONE });
        // poly = 1 + r * (1 + r * (c2 + r * (c3 + r * (c4 + r * c5)))), the ones from the constant LReg.
        load_bits!($r, EXP_TAYLOR_C5);
        load_bits!($t, EXP_TAYLOR_C4);
        tti!(SfpMad { a: $k, b: $r, c: $t, dest: $r, mode: MAD_NONE });
        load_bits!($t, EXP_TAYLOR_C3);
        tti!(SfpMad { a: $k, b: $r, c: $t, dest: $r, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: $t, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpMad { a: $k, b: $r, c: $t, dest: $r, mode: MAD_NONE });
        tti!(SfpMad { a: $k, b: $r, c: LREG_ONE, dest: $r, mode: MAD_NONE });
        tti!(SfpMad { a: $k, b: $r, c: LREG_ONE, dest: $k, mode: MAD_NONE });
        // x_poly = x * poly, and new_exp = its exponent, as the float holds it, plus k_int.
        tti!(SfpMul { a: $x, b: $k, c: LREG_ZERO, dest: $k, mode: MAD_NONE });
        tti!(SfpExExp { imm: 0, src: $k, dest: $r, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: 0, src: $k_int, dest: $r, mode: IADD_CC_NONE });
        // result = 0.0; v_if(new_exp > 0) { result = setexp(x_poly, new_exp); }, in x's LReg, which nothing reads
        // again. The compare is 0 - new_exp < 0, on a copy; the zero is written in every lane, whatever the flags;
        // and SFPSETEXP takes the exponent from its `dest`, so new_exp is copied there in the v_if's lanes.
        tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
        tti!(SfpMov { src: $r, dest: $x, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: $x, mode: IADD_SUB });
        tti!(SfpMov { src: LREG_ZERO, dest: $x, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: $r, dest: $x, mode: MOV_NONE });
        if $x_exp != $x {
            tti!(SfpMov { src: $x, dest: $x_exp, mode: MOV_ALL_LANES });
        }
        tti!(SfpSetExp { imm: 0, src: $k, dest: $x_exp, mode: SETEXP_NONE });
        tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
    };
}

/// The LRegs the compiler holds the values of a vector of the derivative in, a field for each value; values whose
/// lives do not overlap share an LReg. The two Dst formats differ in a few instructions, and with them in some
/// LRegs: see the two tables.
#[derive(Clone, Copy)]
struct DerivativeLRegs {
    /// Whether Dst holds 32-bit data (the C++ kernel's `is_fp32_dest_acc_en`).
    fp32: bool,
    x: u32,
    /// `x * x` for the tail; a 32-bit Dst has it from the start, and for the core polynomial too.
    x2: u32,
    /// `x * x` for the core polynomial.
    u: u32,
    /// For a 32-bit Dst -x until the first compare; then the result.
    result: u32,
    /// The bounds of the three compares.
    bound: u32,
    /// The core polynomial h of u, by Horner's scheme.
    h: u32,
    /// Its coefficients.
    h_coefficient: u32,
    /// The polynomial's last step.
    h_last: u32,
    /// 0.5.
    half: u32,
    /// `x2 * -0.5`, the exponential's argument on the tail.
    t: u32,
    // The scratch of `x_times_exp_negative_tail!`, and its result.
    r: u32,
    k_int: u32,
    k: u32,
    x_exp: u32,
    /// `1 / x2`, then the correction.
    inv_x2: u32,
    /// `1 - inv_x2`, then 1/sqrt(2 pi).
    term: u32,
}

/// A vector for a 16-bit Dst.
const DERIVATIVE_BF16: DerivativeLRegs = DerivativeLRegs {
    fp32: false,
    x: 2,
    x2: 4,
    u: 1,
    result: 3,
    bound: 0,
    h: 0,
    h_coefficient: 4,
    h_last: 1,
    half: 0,
    t: 6,
    r: 1,
    k_int: 5,
    k: 0,
    x_exp: 1,
    inv_x2: 0,
    term: 2,
};

/// A vector for a 32-bit Dst: x2 is live from the start to the reciprocal, in the LReg the other form's u has.
const DERIVATIVE_FP32: DerivativeLRegs =
    DerivativeLRegs { fp32: true, x2: 1, h_last: 0, half: 4, r: 4, x_exp: 2, term: 1, ..DERIVATIVE_BF16 };

/// A vector to GELU's derivative, with the LRegs of the table `$lregs` (calculate_gelu_derivative_polynomial's loop
/// body: calculate_gelu_derivative_simple, and for a 16-bit Dst the rounding to BF16). The result is 1.0 from
/// 3.1719; `0.5 + x * h(x^2)` from -3.0; `x * exp(-x^2 / 2) / sqrt(2 pi)` above -13.375, times the correction
/// `1 - 1/x^2 + 1/x^4` unless `$approximation_mode`; and zero below.
macro_rules! derivative_vector {
    ($lregs:expr, $approximation_mode:expr) => {{
        const R: DerivativeLRegs = $lregs;
        tti!(dst_load(R.x, 0));
        if R.fp32 {
            // neg_x = x * -1 and x = x * 1, as SFPMADs: either makes the canonical NaN of any NaN, which the
            // compares below then keep out of the saturated region and send into the polynomial.
            tti!(SfpMad { a: R.x, b: LREG_NEG_ONE, c: LREG_ZERO, dest: R.result, mode: MAD_NONE });
            tti!(SfpMad { a: R.x, b: LREG_ONE, c: LREG_ZERO, dest: R.x, mode: MAD_NONE });
            tti!(SfpMul { a: R.x, b: R.x, c: LREG_ZERO, dest: R.x2, mode: MAD_NONE });
            // v_if(neg_x <= -GELU_DERIV_SAT_ONE)
            load_bits!(R.bound, NEG_GELU_DERIV_SAT_ONE);
            tti!(SfpLe { imm: 0, src: R.bound, dest: R.result, mode: SFPCMP_SET_CC });
        } else {
            // v_if(x >= GELU_DERIV_SAT_ONE), as GELU_DERIV_SAT_ONE <= x.
            load_bits!(R.bound, GELU_DERIV_SAT_ONE);
            tti!(SfpLe { imm: 0, src: R.x, dest: R.bound, mode: SFPCMP_SET_CC });
        }
        // result = 0.0 in every lane, whatever the flags: it is first written here. Then 1.0 in the v_if's.
        tti!(SfpMov { src: LREG_ZERO, dest: R.result, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: LREG_ONE, dest: R.result, mode: MOV_NONE });
        // v_elseif(x >= -3.0), as -3.0 <= x: the other lanes, pushed for the next v_elseif to start from.
        tti!(SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 });
        tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
        tti!(SfpLoadI { lreg: R.bound, format: ImmFormat::Bf16, imm: BF16_NEG_3 });
        tti!(SfpLe { imm: 0, src: R.x, dest: R.bound, mode: SFPCMP_SET_CC });
        if !R.fp32 {
            tti!(SfpMul { a: R.x, b: R.x, c: LREG_ZERO, dest: R.u, mode: MAD_NONE });
        }
        // h = c0 + u * (c1 + .. + u * (c7 + u * c8))
        load_bits!(R.h, GELU_DERIV_H8);
        load_bits!(R.h_coefficient, GELU_DERIV_H7);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H6);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H5);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H4);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H3);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H2);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H1);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h, mode: MAD_NONE });
        load_bits!(R.h_coefficient, GELU_DERIV_H0);
        tti!(SfpMad { a: R.u, b: R.h, c: R.h_coefficient, dest: R.h_last, mode: MAD_NONE });
        // result = 0.5 + x * h
        tti!(SfpLoadI { lreg: R.half, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpMad { a: R.x, b: R.h_last, c: R.half, dest: R.result, mode: MAD_NONE });
        // v_elseif(x > -13.375)
        tti!(SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 });
        tti!(SfpLoadI { lreg: R.bound, format: ImmFormat::Bf16, imm: BF16_NEG_13_375 });
        tti!(SfpGt { imm: 0, src: R.bound, dest: R.x, mode: SFPCMP_SET_CC });
        if !R.fp32 {
            tti!(SfpMul { a: R.x, b: R.x, c: LREG_ZERO, dest: R.x2, mode: MAD_NONE });
        }
        // t = x2 * -0.5, on a copy of x2.
        tti!(SfpMov { src: R.x2, dest: R.t, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: BF16_NEG_HALF, dest: R.t, mode: MAD_NONE });
        x_times_exp_negative_tail!(x: R.x, t: R.t, r: R.r, k_int: R.k_int, k: R.k, x_exp: R.x_exp);
        if $approximation_mode {
            // result = x_exp * INV_SQRT_2PI. No launch of the test runs the C++ kernel in this mode, so the
            // compiler's instructions for it are not known: these two are this port's.
            load_bits!(R.term, INV_SQRT_2PI);
            tti!(SfpMul { a: R.x_exp, b: R.term, c: LREG_ZERO, dest: R.result, mode: MAD_NONE });
        } else {
            // inv_x2 = 1 / x2: two Newton-Raphson steps for 32 bits, one for BF16. The scratch is LRegs the tail
            // has left free.
            if R.fp32 {
                reciprocal_iter_2!(R.x2, R.inv_x2, R.k_int, R.r);
            } else {
                reciprocal_iter_1!(R.x2, R.inv_x2, R.x);
            }
            // correction = 1.0 - inv_x2 + inv_x2 * inv_x2: the difference is an SFPADD with its product,
            // 1.0 * inv_x2, negated.
            tti!(SfpAdd { a: LREG_ONE, b: R.inv_x2, c: LREG_ONE, dest: R.term, mode: MAD_NEGATE_A });
            tti!(SfpMad { a: R.inv_x2, b: R.inv_x2, c: R.term, dest: R.inv_x2, mode: MAD_NONE });
            // result = x_exp * INV_SQRT_2PI * correction
            load_bits!(R.term, INV_SQRT_2PI);
            tti!(SfpMul { a: R.x_exp, b: R.term, c: LREG_ZERO, dest: R.x_exp, mode: MAD_NONE });
            tti!(SfpMul { a: R.x_exp, b: R.inv_x2, c: LREG_ZERO, dest: R.result, mode: MAD_NONE });
        }
        // v_endif
        tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
        tti!(ALL_LANES);
        if !R.fp32 {
            // To BF16, round to nearest: the store truncates. The conversion has no second operand; the compiler
            // fills `b` with 9.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: R.result,
                dest: R.result,
                mode: STOCH_FP32_TO_BF16
            });
        }
        tti!(dst_store(R.result, 0));
        tti!(NEXT_VECTOR);
    }};
}

/// The row counters to zero, and outside the approximation mode the reciprocal's constant
/// (gelu_derivative_polynomial_init). Follows the frame's `init`.
pub fn derivative_init(approximation_mode: bool) {
    math_common::reset_counters();
    if !approximation_mode {
        reciprocal_init();
    }
}

/// `iterations` vectors to GELU's derivative at them (calculate_gelu_derivative_polynomial), for a 16-bit Dst
/// rounded to BF16. The approximation mode leaves the tail's correction out; `derivative_init` must have been
/// called with the same mode.
pub fn calculate_derivative(approximation_mode: bool, is_fp32_dest_acc_en: bool, iterations: u32) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            derivative_vector!(DERIVATIVE_FP32, approximation_mode);
        } else {
            derivative_vector!(DERIVATIVE_BF16, approximation_mode);
        }
    }
}
