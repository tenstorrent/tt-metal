// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! A float tile to the power of a scalar exponent (ckernel_sfpu_unary_power.h: sfpu_unary_pow_init and
//! calculate_unary_power; the header's calculate_unary_power_iterative is not here).
//!
//! `base ** pow` is `2 ** (pow * log2|base|)`, with the cases a logarithm does not cover (a negative base, a zero
//! base) put right afterwards. A 16-bit Dst takes the exp_21f algorithm of Moroz et al. 2022
//! (https://doi.org/10.1109/MSP.2022.3157460), a 32-bit Dst the double-float core of ckernel_sfpu_pow_df.h, which
//! carries `pow * log2|base|` as an exact high part and a low part.
//!
//! The C++ kernel is built from functions of other headers, and the reverse power (rpow.rs) from the same ones. They
//! are ported here, for the two files alone, until those headers have files of their own:
//! - ckernel_sfpu_pow_df.h: `log2x2_df`, `pow_z_df`, `exp2_poly`, `pow2_df` (the 32-bit core);
//! - ckernel_sfpu_exp.h: `round_to_nearest_int32`;
//! - ckernel_sfpu_conversions.h: `float_to_int32_positive`.
//!
//! The compiler inlines the 32-bit core into each kernel that uses it and numbers the LRegs of each instance its own
//! way, so the core is generic over a table of LRegs (`PowDf`), one per instance. None of the compiled kernels has
//! an SFPNOP.
use super::*;

const SIGN_BIT: u32 = 0x8000_0000;
/// The bits of +infinity; above them, sign aside, a float is a NaN.
const INFINITY: u32 = 0x7f80_0000;

// The constants sfpu_unary_pow_init programs.
const LOG2_E: u32 = 0x3fb8_aa3b; // 1.4426950408889634: 1 / ln(2)
pub(super) const LOW_THRESHOLD: u32 = 0xc2fe_0000; // -127.0
const QUIET_NAN: u32 = 0x7fc0_0000;

// Values exact as BF16, each the 16 bits of the SFPLOADI, SFPADDI or SFPMULI that carries it.
const HALF_BF16: u32 = 0x3f00; // 0.5
const TWO_BF16: u32 = 0x4000; // 2.0
pub(super) const INFINITY_BF16: u32 = 0x7f80;
pub(super) const NAN_BF16: u32 = 0x7fc0; // a quiet NaN
const ROUNDING_BIAS_BF16: u32 = 0x4b40; // 2^23 + 2^22 (_sfpu_round_to_nearest_int32_'s c231)
const NEG_ROUNDING_BIAS_BF16: u32 = 0xcb40;

// The 16-bit kernel's log2 of x in [1, 2), a cubic (rminimax), highest power first.
const LOG2_C3: u32 = 0x3e11_1cd0; // 0x2.44734p-4
const LOG2_C2: u32 = 0xbf5e_712a; // -0xd.e712ap-4
const LOG2_C1: u32 = 0x4013_d4e2; // 0x2.4f5388p+0
const LOG2_C0: u32 = 0xbfca_94c9; // -0x1.952992p+0

// exp_21f's constants: the bits of 1.0 (0x3f80_0000) as a number, 1065353216.0, which is exact as BF16; the factor
// d1; and the two integers its mantissa polynomial adds.
const ONE_BITS_AS_FLOAT_BF16: u32 = 0x4e7e;
const EXP_21F_D1: u32 = 0x332c_a418; // 0.40196114e-7
const EXP_21F_D2: u32 = 0x00f9_4ee7;
const EXP_21F_D3: u32 = 0x560e;

/// The bias of an FP32 exponent, and the width of its mantissa.
const EXPONENT_BIAS: u32 = 127;
const MANTISSA_BITS: u32 = 23;
const INT32_MAX: u32 = 0x7fff_ffff;

// SFPIADD's 12-bit immediate for the compares with a constant: the exponent less 23 (a shift amount), less 31 (not
// negative: the value does not fit an int32), and a biased exponent less 255 (not negative: an infinity or a NaN).
const NEG_MANTISSA_BITS: u32 = (-23i32 as u32) & 0xfff;
const NEG_31: u32 = (-31i32 as u32) & 0xfff;
pub(super) const NEG_255: u32 = (-255i32 as u32) & 0xfff;

// The constants of the 32-bit core (namespace pow_df of ckernel_sfpu_pow_df.h).
const REDUCTION_BASE_BF16: u32 = 0x3f35; // 0.70703125: |x| = 2^k * m with m in [0.70703125, 1.4140625)
const TWO_POW_M22_BF16: u32 = 0x3480; // 2^-22
const SEED_A_FP16: u32 = 0x3be2; // 0.9853515625
const SEED_B_FP16: u32 = 0x33a6; // 0.239013671875
const KH_BF16: u32 = 0x40b8; // 5.75: 4 / ln(2) = KH + KL
const KL: u32 = 0x3caa_3b29; // 0x1.547652p-6
const P1: u32 = 0x3ff6_384e; // 0x1.ec709cp+0
const P2: u32 = 0x3f93_bbec; // 0x1.2777d8p+0
const P3_FP16: u32 = 0x3a96; // 0x1.a58p-1
const P4_FP16: u32 = 0x3972; // 0x1.5c8p-1
const E6_FP16: u32 = 0x08d6; // 0x1.358p-13
const E5_FP16: u32 = 0x157c; // 0x1.5f0p-10
const E4_FP16: u32 = 0x20ed; // 0x1.3b4p-7
const E3: u32 = 0x3d63_57c9; // 0x1.c6af92p-5
const E2: u32 = 0x3e75_fde1; // 0x1.ebfbc2p-3
const E1: u32 = 0x3f31_7218; // 0x1.62e43p-1
const LOWER_CLAMP_BF16: u32 = 0xc2fd; // -126.5

// The LRegs the unary kernels have their values in, whatever the Dst width: the exponent for the whole call, a
// vector's base, its absolute value at the end, and the power before the special cases.
const POW: u32 = 1;
const BASE: u32 = 2;
const ABS_BASE: u32 = 3;
const Y: u32 = 4;

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. (trigonometry.rs has the same macro.)
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg `lreg` takes the FP32 value of bit pattern `bits` the way a compiled kernel loads a float it has only at run
/// time: the low half, then the high half, whatever the value.
#[inline(always)]
pub(super) fn load_run_time_float(lreg: u32, bits: u32) {
    push(SfpLoadI { lreg, format: ImmFormat::UInt16, imm: bits & 0xffff });
    push(SfpLoadI { lreg, format: ImmFormat::High16, imm: bits >> 16 });
}

/// LReg `dest` takes LReg `src` rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`;
/// _pow_df_rnd8_, which keeps 8 significant bits that way). A float conversion does not read `b`; the compiler
/// names the constant zero there.
pub(super) const fn to_bf16_nearest(src: u32, dest: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src, dest, mode: STOCH_FP32_TO_BF16 }
}

/// LReg `dest` takes LReg `src` rounded to the nearest whole number, as a sign-magnitude integer of 16 bits (sfpi's
/// `convert<vSMag16>` with `RoundMode::Nearest`).
pub(super) const fn to_sm16_nearest(src: u32, dest: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src, dest, mode: STOCH_FP32_TO_SMAG16 }
}

/// LReg `lreg`, an integer, shifted left by 31 bits in place: its lowest bit becomes the sign bit (the shift in
/// sfpi's `setsgn2`).
pub(super) const fn lowest_bit_to_sign(lreg: u32) -> SfpShft {
    SfpShft { imm: 31, src: lreg, dest: lreg, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC }
}

// The unary power -----------------------------------------------------------------------------------------------------

/// The constants the 16-bit kernel and the special cases read from the programmable LRegs: 1 / ln(2), -127 and a
/// quiet NaN (sfpu_unary_pow_init). Follows the frame's `init`.
pub fn init() {
    set_prgm_float(LREG_PRGM0, LOG2_E);
    set_prgm_float(LREG_PRGM1, LOW_THRESHOLD);
    set_prgm_float(LREG_PRGM2, QUIET_NAN);
}

/// `iterations` vectors to the power `exponent`, an FP32 bit pattern (calculate_unary_power).
///
/// The compiled C++ kernel takes the exponent at run time in both Dst widths, so any value gives these instructions.
/// Its loop is unrolled eight times, which shows in the 16-bit kernel alone (`power_21f`). A call of eight vectors
/// or fewer the compiler unrolls whole, with LRegs numbered another way from vector to vector: that is not
/// followed here.
#[inline(never)]
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, exponent: u32) {
    if is_fp32_dest_acc_en {
        unary_power_fp32(iterations, exponent);
    } else {
        unary_power_bf16(iterations, exponent);
    }
}

/// Whether the float of bit pattern `bits` compares `>= 0.0` (the C++ kernels' `pow_scalar >= 0.0f`): either zero,
/// and any value with the sign bit clear that is not a NaN.
const fn is_non_negative(bits: u32) -> bool {
    let magnitude = bits & !SIGN_BIT;
    magnitude == 0 || (bits & SIGN_BIT == 0 && magnitude <= INFINITY)
}

/// The 16-bit Dst's kernel (_sfpu_unary_power_bf16_).
fn unary_power_bf16(iterations: u32, exponent: u32) {
    load_run_time_float(POW, exponent);
    if is_non_negative(exponent) {
        for vectors_left in (0..iterations).rev() {
            tti!(dst_load(BASE, 0));
            power_21f::<true>(vectors_left);
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    } else {
        for vectors_left in (0..iterations).rev() {
            tti!(dst_load(BASE, 0));
            power_21f::<false>(vectors_left);
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    }
}

/// The 32-bit Dst's kernel (_sfpu_unary_power_fp32_).
fn unary_power_fp32(iterations: u32, exponent: u32) {
    // An infinite exponent goes in as the largest finite float of its sign, its bits less one: every base gives the
    // same result with both, and the core then needs no check for an infinite exponent.
    let exponent = if exponent & !SIGN_BIT == INFINITY { exponent.wrapping_sub(1) } else { exponent };
    load_run_time_float(POW, exponent);
    if is_non_negative(exponent) {
        for _ in 0..iterations {
            tti!(dst_load(BASE, 0));
            power_61f::<PositiveExponent, true>();
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    } else {
        for _ in 0..iterations {
            tti!(dst_load(BASE, 0));
            power_61f::<NegativeExponent, false>();
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    }
}

/// LReg 0 takes `base ** pow` rounded to BF16, for the base in LReg `BASE` and the exponent in LReg `POW`
/// (_sfpu_unary_power_21f_). `vectors_left` is how many vectors of the call follow this one. The compiled loop does
/// eight vectors a round, behind the vectors that do not fill a round, and the compiler has the special cases'
/// temporary in LReg 4 in the last vector of each of those stretches, and in LReg 5 in the others.
fn power_21f<const IS_POSITIVE_EXPONENT: bool>(vectors_left: u32) {
    tti!(SfpAbs { imm: 0, src: BASE, dest: ABS_BASE, mode: SFPABS_FLOAT });
    exp_21f();
    if vectors_left & 7 == 0 {
        special_cases::<IS_POSITIVE_EXPONENT, 4>();
    } else {
        special_cases::<IS_POSITIVE_EXPONENT, 5>();
    }
    // The store truncates to 16 bits, so the result is rounded first.
    tti!(to_bf16_nearest(0, 0));
}

/// LReg 0 takes `base ** pow`, for the base in LReg `BASE` and the exponent in LReg `POW`
/// (_sfpu_unary_power_61f_updated_). Both instances leave the core's result in LReg `Y`.
fn power_61f<R: PowDf, const IS_POSITIVE_EXPONENT: bool>() {
    tti!(SfpAbs { imm: 0, src: BASE, dest: R::ABS_BASE, mode: SFPABS_FLOAT });
    pow_z_df::<R>();
    pow2_df::<R>();
    // |base| again, as the C++ source has it: the core has no LReg to keep it in.
    tti!(SfpAbs { imm: 0, src: BASE, dest: ABS_BASE, mode: SFPABS_FLOAT });
    special_cases::<IS_POSITIVE_EXPONENT, 4>();
}

/// LReg 0 takes the power in LReg `Y`, put right where the base is negative or zero: the end of both
/// _sfpu_unary_power_21f_ and _sfpu_unary_power_61f_updated_. LReg `ABS_BASE` holds |base|; LReg `BASE` and 5 are
/// used on the way, and LReg `T`, which is 4 or 5 by the instance.
fn special_cases<const IS_POSITIVE_EXPONENT: bool, const T: u32>() {
    // v_if (base < 0): zero is greater than the base, the negative zero included.
    tti!(SfpGt { imm: 0, src: BASE, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // pow_int = pow rounded to a 16-bit integer, in LReg 5; pow_rounded = that as a float, where the base was.
    tti!(to_sm16_nearest(POW, 5));
    tti!(SfpCast { src: 5, dest: BASE, mode: SFPCAST_SM32_TO_FP32_RNE });
    // y = setsgn2(y, pow_int): negative where the exponent is odd. The result goes to LReg 0 in every lane first.
    tti!(lowest_bit_to_sign(5));
    tti!(SfpMov { src: Y, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpMov { src: 5, dest: 0, mode: MOV_NONE });
    tti!(SfpSetSgn { imm: 0, src: Y, dest: 0, mode: SETSGN_FROM_DEST });
    // v_if (pow_rounded != pow), an integer subtract of the bits: a negative base to a power that is no whole number.
    tti!(SfpMov { src: POW, dest: T, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: BASE, dest: T, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: T, dest: 0, mode: SETCC_NE0 });
    tti!(SfpMov { src: LREG_PRGM2, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
    // The logarithm takes zero for 2^-127, so a zero base is set apart here, behind the sign's branch, which takes
    // the negative zero for a negative base.
    tti!(SfpSetCc { imm: 0, src: ABS_BASE, dest: 0, mode: SETCC_EQ0 });
    if IS_POSITIVE_EXPONENT {
        // v_if (abs_base == 0 && pow > 0): zero. A zero exponent keeps the 1 the core gives.
        tti!(SfpGt { imm: 0, src: LREG_ZERO, dest: POW, mode: SFPCMP_SET_CC });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    } else {
        // v_if (abs_base == 0): a negative power of zero is a NaN here.
        tti!(SfpMov { src: LREG_PRGM2, dest: 0, mode: MOV_NONE });
    }
    tti!(ALL_LANES);
}

// The 16-bit kernels' exp_21f -----------------------------------------------------------------------------------------

/// LReg 0, a float that is not negative, to an int32 in place (_float_to_int32_positive_): the mantissa with its
/// hidden one, shifted left by the exponent less 23; zero below 1.0, and INT32_MAX from 2^31 up. LReg `EXP` and
/// `TMP` are used on the way.
fn float_to_int32_positive<const EXP: u32, const TMP: u32>() {
    tti!(SfpExExp { imm: 0, src: 0, dest: EXP, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD8 });
    tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: EXP, dest: TMP, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpShft { imm: 0, src: TMP, dest: 0, mode: SFPSHFT_NONE });
    // v_if (exp < 0)
    tti!(SfpSetCc { imm: 0, src: EXP, dest: 0, mode: SETCC_LT0 });
    tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    // v_elseif (exp >= 31)
    tti!(SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 });
    tti!(SfpIAdd { imm: NEG_31, src: EXP, dest: EXP, mode: IADD_IMM | IADD_CC_GTE0 });
    load_fp32!(EXP, INT32_MAX);
    tti!(SfpMov { src: EXP, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
}

/// LReg 4 takes `2 ** (pow * log2|base|)` by the exp_21f algorithm: what _sfpu_unary_power_21f_ and
/// _sfpu_binary_power_21f_ (ckernel_sfpu_binary_pow.h) both do between the base's absolute value and their special
/// cases, and the compiler gives the same instructions in both. The base is in LReg 2, its absolute value in LReg 3
/// and the exponent in LReg 1, which all stay; LReg 0 and 5 to 7 are used on the way. Programmable constant 0 is
/// 1 / ln(2) and 1 is -127.
pub(super) fn exp_21f() {
    // x = |base| with its exponent set to the bias: in [1, 2).
    tti!(SfpSetExp { imm: EXPONENT_BIAS, src: 3, dest: 0, mode: SETEXP_IMM });
    // series = ((C3 * x + C2) * x + C1) * x + C0.
    load_fp32!(4, LOG2_C3);
    load_fp32!(5, LOG2_C2);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 4, mode: MAD_NONE });
    load_fp32!(5, LOG2_C1);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 4, mode: MAD_NONE });
    load_fp32!(5, LOG2_C0);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    // The base's exponent as a float: two's complement to sign-magnitude, and that to FP32.
    tti!(SfpExExp { imm: 0, src: 2, dest: 4, mode: SFPEXEXP_DEBIAS });
    tti!(SfpCast { src: 4, dest: 4, mode: SFPCAST_INT32_SM32 });
    tti!(SfpCast { src: 4, dest: 4, mode: SFPCAST_SM32_TO_FP32_RNE });
    // log2|base| = series / ln(2) + exponent; z = pow * log2|base|.
    tti!(SfpMad { a: 0, b: LREG_PRGM0, c: 4, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    // v_if (z < -127) z = -127: below it the steps that follow overflow.
    tti!(SfpMov { src: LREG_PRGM1, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpGt { imm: 0, src: 0, dest: 4, mode: SFPCMP_SET_CC });
    tti!(SfpMov { src: 4, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
    // z = int32(z * 2^23 + 0x3f80_0000): the bits of 2^z's exponent, and below them the fraction of z.
    tti!(SfpDivP2 { imm: MANTISSA_BITS, src: 0, dest: 0, mode: SFPDIVP2_ADD });
    tti!(SfpAddI { imm: ONE_BITS_AS_FLOAT_BF16, dest: 0, mode: MAD_NONE });
    float_to_int32_positive::<4, 5>();
    // zii = z's exponent field, in LReg 4; zif = its mantissa field.
    tti!(SfpExExp { imm: 0, src: 0, dest: 4, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD9 });
    // zif = int32(d1 * float(D2 + zif) * float(D3 + zif)).
    load_fp32!(5, EXP_21F_D1);
    load_fp32!(6, EXP_21F_D2);
    tti!(SfpIAdd { imm: 0, src: 0, dest: 6, mode: IADD_CC_NONE });
    tti!(SfpCast { src: 6, dest: 6, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::UInt16, imm: EXP_21F_D3 });
    tti!(SfpIAdd { imm: 0, src: 0, dest: 7, mode: IADD_CC_NONE });
    tti!(SfpCast { src: 7, dest: 7, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMul { a: 5, b: 6, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 7, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    float_to_int32_positive::<5, 6>();
    // The result is zif as a float's bits, with the exponent 127 + zii.
    tti!(SfpIAdd { imm: EXPONENT_BIAS, src: 4, dest: 4, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpSetExp { imm: 0, src: 0, dest: 4, mode: SETEXP_NONE });
}

// The 32-bit kernels' core (ckernel_sfpu_pow_df.h) --------------------------------------------------------------------

/// The LRegs one compiled instance of the 32-bit core (`pow_z_df`, then `pow2_df`) has its values in. The
/// instructions of the instances are the same, in the same order; the LRegs are not. What every instance has in the
/// same LReg is written out in the functions: LReg 0, the scratch of most steps, and LReg 3 to 6 in places.
pub(super) trait PowDf {
    /// The exponent, which the core reads and leaves.
    const POW: u32;

    // log2x2_df.
    /// `|base|` on entry; then `2k` as a float, and from it the first terms of `tl`.
    const ABS_BASE: u32;
    /// `m`.
    const M: u32;
    /// `dl`, the low part of `m + 1`.
    const DL: u32;
    /// `u = m - 1`.
    const U: u32;
    /// `sh`, then `sh * KH`.
    const SH: u32;
    /// The remainder `u - sh * (dh + dl)`.
    const REM: u32;
    /// `sl`.
    const SL: u32;
    /// `zc = sh + sl`, and at the end `tl`.
    const ZC: u32;
    /// `th`.
    const TH: u32;
    /// The constant KH, for its product with `sl`.
    const KH: u32;
    /// `w = zc * zc`.
    const W: u32;
    /// The coefficients of P, one after another.
    const P: u32;

    // pow_z_df.
    /// `h = pow / 2`, then `h * tl`.
    const H: u32;
    /// `yh`, then `z_hi`, then `z_hi - s`.
    const Z_HI: u32;

    // pow2_df.
    /// `s = z_hi + z_lo`.
    const S: u32;
    /// The lower clamp, for the compare with `s`.
    const CLAMP: u32;
    /// Where the clamped `s` is read from at the end: `S`, or a copy the compiler makes where it reuses `S`.
    const S_KEPT: u32;
    /// Of those two, the one the rounding reads.
    const ROUND_FROM: u32;
    /// `k`, which is `s` rounded to a whole number.
    const K: u32;
    /// The result's biased exponent.
    const OUT_EXP: u32;
    /// The result.
    const Y: u32;
    /// The C++ function's POW_CAN_BE_INF: whether an infinite `z_hi` is checked for.
    const POW_CAN_BE_INF: bool;
}

/// The instance in _sfpu_unary_power_61f_updated_ for an exponent that is not negative.
struct PositiveExponent;

impl PowDf for PositiveExponent {
    const POW: u32 = POW;
    const ABS_BASE: u32 = 4;
    const M: u32 = 3;
    const DL: u32 = 6;
    const U: u32 = 7;
    const SH: u32 = 3;
    const REM: u32 = 5;
    const SL: u32 = 5;
    const ZC: u32 = 7;
    const TH: u32 = 6;
    const KH: u32 = 3;
    const W: u32 = 4;
    const P: u32 = 5;
    const H: u32 = 4;
    const Z_HI: u32 = 3;
    const S: u32 = 4;
    const CLAMP: u32 = 3;
    const S_KEPT: u32 = 5;
    const ROUND_FROM: u32 = 4;
    const K: u32 = 4;
    const OUT_EXP: u32 = 5;
    const Y: u32 = Y;
    const POW_CAN_BE_INF: bool = false;
}

/// The instance in _sfpu_unary_power_61f_updated_ for a negative exponent.
struct NegativeExponent;

impl PowDf for NegativeExponent {
    const POW: u32 = POW;
    const ABS_BASE: u32 = 3;
    const M: u32 = 4;
    const DL: u32 = 7;
    const U: u32 = 4;
    const SH: u32 = 6;
    const REM: u32 = 7;
    const SL: u32 = 0;
    const ZC: u32 = 5;
    const TH: u32 = 4;
    const KH: u32 = 6;
    const W: u32 = 6;
    const P: u32 = 7;
    const H: u32 = 3;
    const Z_HI: u32 = 6;
    const S: u32 = 3;
    const CLAMP: u32 = 4;
    const S_KEPT: u32 = 5;
    const ROUND_FROM: u32 = 5;
    const K: u32 = 4;
    const OUT_EXP: u32 = 5;
    const Y: u32 = Y;
    const POW_CAN_BE_INF: bool = false;
}

/// `2 * log2|x| = th + tl`, with `th` rounded to 8 significant bits, for the `|x|` in LReg `R::ABS_BASE`
/// (_sfpu_log2x2_df_). `th` is left in LReg `R::TH` and `tl` in LReg `R::ZC`.
fn log2x2_df<R: PowDf>() {
    // |x| = 2^k * m: e = the bits of |x| less the bits of 0.70703125, mantissa cleared, which is k << 23, and m is
    // the bits of |x| less e.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: REDUCTION_BASE_BF16 });
    tti!(SfpIAdd { imm: 0, src: R::ABS_BASE, dest: 0, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetMan { imm: 0, src: 0, dest: 0, mode: SFPSETMAN_IMM });
    tti!(SfpMov { src: 0, dest: R::M, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: R::ABS_BASE, dest: R::M, mode: IADD_SUB | IADD_CC_NONE });
    // kf = 2k as a float: |e| converted, e's sign put back, times 2^-22.
    tti!(SfpAbs { imm: 0, src: 0, dest: R::ABS_BASE, mode: SFPABS_INT });
    tti!(SfpCast { src: R::ABS_BASE, dest: R::ABS_BASE, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpSetSgn { imm: 0, src: R::ABS_BASE, dest: 0, mode: SETSGN_FROM_DEST });
    tti!(SfpMulI { imm: TWO_POW_M22_BF16, dest: 0, mode: MAD_NONE });
    tti!(SfpMov { src: 0, dest: R::ABS_BASE, mode: MOV_ALL_LANES });
    // d = m + 1, in LReg 5; r = 1 / d, in LReg 0: the seed SEED_A - SEED_B * d and two Newton steps
    // r = r * (2 - d * r).
    tti!(SfpAdd { a: LREG_ONE, b: R::M, c: LREG_ONE, dest: 5, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: SEED_B_FP16 });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Fp16, imm: SEED_A_FP16 });
    tti!(SfpMad { a: 5, b: 0, c: 6, dest: 0, mode: MAD_NEGATE_A });
    for _ in 0..2 {
        tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: TWO_BF16 });
        tti!(SfpMad { a: 5, b: 0, c: 6, dest: 6, mode: MAD_NEGATE_A });
        tti!(SfpMul { a: 0, b: 6, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    }
    // m + 1 = dh + dl exactly: dh = d rounded, in LReg 5; dl = m - (dh - 1), taken as m + (1 - dh).
    tti!(to_bf16_nearest(5, 5));
    tti!(SfpAdd { a: LREG_ONE, b: 5, c: LREG_NEG_ONE, dest: R::DL, mode: MAD_NEGATE_A | MAD_NEGATE_C });
    tti!(SfpAdd { a: LREG_ONE, b: R::M, c: R::DL, dest: R::DL, mode: MAD_NONE });
    // s = (m - 1) / (m + 1) = sh + sl: u = m - 1; sh = u * r rounded; sl = (u - sh * dh - sh * dl) * r.
    tti!(SfpAdd { a: LREG_ONE, b: R::M, c: LREG_NEG_ONE, dest: R::U, mode: MAD_NONE });
    tti!(SfpMul { a: R::U, b: 0, c: LREG_ZERO, dest: R::SH, mode: MAD_NONE });
    tti!(to_bf16_nearest(R::SH, R::SH));
    tti!(SfpMad { a: R::SH, b: 5, c: R::U, dest: 5, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: R::SH, b: R::DL, c: 5, dest: R::REM, mode: MAD_NEGATE_A });
    tti!(SfpMul { a: R::REM, b: 0, c: LREG_ZERO, dest: R::SL, mode: MAD_NONE });
    // zc = sh + sl: s rounded once, for the series.
    tti!(SfpAdd { a: LREG_ONE, b: R::SH, c: R::SL, dest: R::ZC, mode: MAD_NONE });
    // a = sh * KH; th = kf + a, rounded; tl = (kf - th) + a, then + sl * KH. That one goes to LReg 3.
    tti!(SfpMulI { imm: KH_BF16, dest: R::SH, mode: MAD_NONE });
    tti!(SfpAdd { a: LREG_ONE, b: R::ABS_BASE, c: R::SH, dest: R::TH, mode: MAD_NONE });
    tti!(to_bf16_nearest(R::TH, R::TH));
    tti!(SfpAdd { a: LREG_ONE, b: R::TH, c: R::ABS_BASE, dest: R::ABS_BASE, mode: MAD_NEGATE_A });
    tti!(SfpAdd { a: LREG_ONE, b: R::ABS_BASE, c: R::SH, dest: R::ABS_BASE, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: R::KH, format: ImmFormat::Bf16, imm: KH_BF16 });
    tti!(SfpMad { a: R::SL, b: R::KH, c: R::ABS_BASE, dest: 3, mode: MAD_NONE });
    // w = zc * zc; p = (((P4 * w + P3) * w + P2) * w + P1) * w + KL, in LReg 0; tl = zc * p + tl.
    tti!(SfpMul { a: R::ZC, b: R::ZC, c: LREG_ZERO, dest: R::W, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: P4_FP16 });
    tti!(SfpLoadI { lreg: R::P, format: ImmFormat::Fp16, imm: P3_FP16 });
    tti!(SfpMad { a: R::W, b: 0, c: R::P, dest: 0, mode: MAD_NONE });
    load_fp32!(R::P, P2);
    tti!(SfpMad { a: 0, b: R::W, c: R::P, dest: 0, mode: MAD_NONE });
    load_fp32!(R::P, P1);
    tti!(SfpMad { a: 0, b: R::W, c: R::P, dest: 0, mode: MAD_NONE });
    load_fp32!(R::P, KL);
    tti!(SfpMad { a: 0, b: R::W, c: R::P, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: R::ZC, b: 0, c: 3, dest: R::ZC, mode: MAD_NONE });
}

/// `pow * log2|x| = z_hi + z_lo` with `z_hi` exact, for the `|x|` in LReg `R::ABS_BASE` (_sfpu_pow_z_df_): half the
/// exponent, split as `log2x2_df` splits twice the logarithm, times that. `z_hi` is left in LReg `R::Z_HI` and `z_lo`
/// in LReg 0.
pub(super) fn pow_z_df<R: PowDf>() {
    log2x2_df::<R>();
    // h = pow / 2; yh = h rounded; yl = h - yh, in LReg 0.
    tti!(SfpMov { src: R::POW, dest: R::H, mode: MOV_ALL_LANES });
    tti!(SfpMulI { imm: HALF_BF16, dest: R::H, mode: MAD_NONE });
    tti!(to_bf16_nearest(R::H, R::Z_HI));
    tti!(SfpAdd { a: LREG_ONE, b: R::Z_HI, c: R::H, dest: 0, mode: MAD_NEGATE_A });
    // z_hi = yh * th; z_lo = yl * th + h * tl.
    tti!(SfpMul { a: R::Z_HI, b: R::TH, c: LREG_ZERO, dest: R::Z_HI, mode: MAD_NONE });
    tti!(SfpMul { a: R::H, b: R::ZC, c: LREG_ZERO, dest: R::H, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: R::TH, c: R::H, dest: 0, mode: MAD_NONE });
}

/// LReg `R::K` takes LReg `R::ROUND_FROM` rounded to the nearest whole number, as a float, and LReg 3 the same as an
/// integer (_sfpu_round_to_nearest_int32_ of ckernel_sfpu_exp.h): adding 2^23 + 2^22 leaves the whole number in the
/// sum's mantissa. LReg 6 holds the sum.
fn round_to_nearest_int32<R: PowDf>() {
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: ROUNDING_BIAS_BF16 });
    tti!(SfpMov { src: R::ROUND_FROM, dest: 6, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: ROUNDING_BIAS_BF16, dest: 6, mode: MAD_NONE });
    tti!(SfpMov { src: 6, dest: R::K, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_ROUNDING_BIAS_BF16, dest: R::K, mode: MAD_NONE });
    tti!(SfpIAdd { imm: 0, src: 6, dest: 3, mode: IADD_SUB | IADD_CC_NONE });
}

/// LReg 0 takes `2 ** f` for the `f` in LReg 4, which is in [-0.5, 0.5] (_sfpu_pow_df_exp2_poly_): a polynomial of
/// degree 6, its coefficients through LReg 5.
fn exp2_poly() {
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: E6_FP16 });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: E5_FP16 });
    tti!(SfpMad { a: 4, b: 0, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: E4_FP16 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    load_fp32!(5, E3);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    load_fp32!(5, E2);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    load_fp32!(5, E1);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_ONE, dest: 0, mode: MAD_NONE });
}

/// LReg `R::Y` takes `2 ** (z_hi + z_lo)`, for the `z_hi` in LReg `R::Z_HI` and the `z_lo` in LReg 0
/// (_sfpu_pow2_df_): `s = z_hi + z_lo` and what the sum lost, `e`; `2 ** ((s - k) + e)` for `k = round(s)`, by the
/// polynomial; and `k` added to that one's exponent. `s` is held at -126.5 from below, under which the result is
/// subnormal; an exponent of 255 or more gives infinity.
pub(super) fn pow2_df<R: PowDf>() {
    tti!(SfpAdd { a: LREG_ONE, b: R::Z_HI, c: 0, dest: R::S, mode: MAD_NONE });
    if R::POW_CAN_BE_INF {
        // v_if (z_hi's biased exponent >= 255) s = z_hi: an infinite exponent leaves z_lo, and so the sum, a NaN.
        // The compiled kernel that has the check takes LReg 5 for the exponent.
        tti!(SfpExExp { imm: 0, src: R::Z_HI, dest: 5, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: NEG_255, src: 5, dest: 5, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpMov { src: R::Z_HI, dest: R::S, mode: MOV_NONE });
        tti!(ALL_LANES);
    }
    // e = z_lo - (s - z_hi), taken as z_lo + (z_hi - s), in LReg 0.
    tti!(SfpAdd { a: LREG_ONE, b: R::Z_HI, c: R::S, dest: R::Z_HI, mode: MAD_NEGATE_C });
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: R::Z_HI, dest: 0, mode: MAD_NONE });
    // v_if (s < -126.5) { s = -126.5; e = 0; }
    tti!(SfpLoadI { lreg: R::CLAMP, format: ImmFormat::Bf16, imm: LOWER_CLAMP_BF16 });
    tti!(SfpGt { imm: 0, src: R::S, dest: R::CLAMP, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: R::S, format: ImmFormat::Bf16, imm: LOWER_CLAMP_BF16 });
    if R::S_KEPT != R::S {
        // The compiler's copy of s, in every lane though it stands inside the branch.
        tti!(SfpMov { src: R::S, dest: R::S_KEPT, mode: MOV_ALL_LANES });
    }
    tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    tti!(ALL_LANES);
    // k = round(s), with k_int in LReg 3; f = (s - k) + e, in LReg 4; 2^f, in LReg 0.
    round_to_nearest_int32::<R>();
    tti!(SfpAdd { a: LREG_ONE, b: R::K, c: R::S_KEPT, dest: 4, mode: MAD_NEGATE_A });
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 0, dest: 4, mode: MAD_NONE });
    exp2_poly();
    // out_exp = 2^f's biased exponent + k_int; y = 2^f with that exponent.
    tti!(SfpExExp { imm: 0, src: 0, dest: R::OUT_EXP, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 3, dest: R::OUT_EXP, mode: IADD_CC_NONE });
    tti!(SfpMov { src: R::OUT_EXP, dest: R::Y, mode: MOV_ALL_LANES });
    tti!(SfpSetExp { imm: 0, src: 0, dest: R::Y, mode: SETEXP_NONE });
    // v_if (out_exp >= 255) y = infinity
    tti!(SfpIAdd { imm: NEG_255, src: R::OUT_EXP, dest: R::OUT_EXP, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpLoadI { lreg: R::Y, format: ImmFormat::Bf16, imm: INFINITY_BF16 });
    tti!(ALL_LANES);
}
