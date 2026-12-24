// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Two to the power of a float tile (ckernel_sfpu_exp2.h, and the whole-tile BF16 form of ckernel_sfpu_exp2_bf16.h
//! and ckernel_sfpu_exp2_bf16_exp2_held.h).
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

// BF16 immediates of SFPADDI, SFPMULI and the one-instruction SFPLOADI.
const BF16_127: u32 = 0x42fe; // 127.0
const BF16_255: u32 = 0x437f; // 255.0
const BF16_INFINITY: u32 = 0x7f80; // +inf

// The 32-bit form's minimax polynomial for 2^f on [-0.5, 0.5], c0 = 1 to c6. The top three are rounded to FP16, one
// SFPLOADI each where they are used; the other three are the operation's programmable constants.
const ACCURATE_C1: u32 = 0x3f31_7217; // 0x1.62e42ep-1
const ACCURATE_C2: u32 = 0x3e75_fdd0; // 0x1.ebfba0p-3
const ACCURATE_C3: u32 = 0x3d63_57ec; // 0x1.c6afd8p-5
const ACCURATE_C4_FP16: u32 = 0x20ed; // 0x1.3b4p-7
const ACCURATE_C5_FP16: u32 = 0x157d; // 0x1.5f4p-10
const ACCURATE_C6_FP16: u32 = 0x0907; // 0x1.41cp-13

// SFPIADD's 12-bit immediates for the 32-bit form's two tests of the result's exponent.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;

// A copy from ckernel_sfpu_exp.h, to merge with the exponential's kernel: the polynomial for 2^x on a fraction
// scaled to [0, 2^23), c0 to c2 (EXP_21F_BF16_C0 to C2).
const EXP_21F_BF16_C0: u32 = 0x3f80_3885; // 1.0017248
const EXP_21F_BF16_C1: u32 = 0x33a8_5ada; // 7.839635491371155e-08
const EXP_21F_BF16_C2: u32 = 0x27ac_a418; // 4.791750143340323e-15

// The whole-tile BF16 form's constants (Exp2Bf16Config): the factor on x, which base two leaves at one, and the same
// polynomial with its coefficients refitted.
const HELD_MULTIPLIER: u32 = 0x3f80_0000; // kMultiplierBits: 1.0
const HELD_C0: u32 = 0x3f80_3884; // kScaledCoefficientBits[0]
const HELD_C1: u32 = 0x33a8_5ade; // kScaledCoefficientBits[1]
const HELD_C2: u32 = 0x27ac_a410; // kScaledCoefficientBits[2]

/// The row counters to zero and, for a 32-bit Dst, the polynomial's c1 to c3 in the programmable constants
/// (exp2_init). Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM0, ACCURATE_C1);
        set_prgm_float(LREG_PRGM1, ACCURATE_C2);
        set_prgm_float(LREG_PRGM2, ACCURATE_C3);
    }
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_exp2): the formats the whole-tile BF16 form below is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// `iterations` vectors to two to their power (calculate_exp2). A 32-bit Dst takes the accurate form; a 16-bit one
/// the form that rounds to BF16, or in approximation mode, over a whole tile that the SFPU reads as BF16, the
/// whole-tile form.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && approximation_mode && iterations == 32 && bf16_dest() {
        calculate_bf16(iterations);
        return;
    }
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            tti!(dst_load(3, 0));
            exp2_fp32_accurate();
        } else {
            tti!(dst_load(0, 0));
            exp2_bf16();
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// LReg 3, x, to 2^x in LReg 0 (_sfpu_exp2_fp32_accurate_): x = j + f with j the nearest integer, 2^f from the
/// polynomial, and j added to the result's exponent. An exponent past the largest gives +inf, one below the smallest
/// zero. LReg 1 to 5 are used on the way.
#[inline(always)]
fn exp2_fp32_accurate() {
    // sm, x as a 16-bit sign-magnitude integer, rounded to nearest; j, that integer as a float; f = x - j, the
    // subtraction as SFPADD with its product negated.
    tti!(SfpStochRnd {
        rounding: Rounding::Nearest,
        imm: 0,
        b: LREG_ZERO,
        src: 3,
        dest: 2,
        mode: STOCH_FP32_TO_SMAG16
    });
    tti!(SfpCast { src: 2, dest: 4, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 3, dest: 1, mode: MAD_NEGATE_A });
    // Horner's steps on f, in LReg 0 and from the fourth on in LReg 2, with the rest of the function scheduled
    // between them.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: ACCURATE_C6_FP16 });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ACCURATE_C5_FP16 });
    tti!(SfpMad { a: 0, b: 1, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: ACCURATE_C4_FP16 });
    tti!(SfpMad { a: 0, b: 1, c: 5, dest: 0, mode: MAD_NONE });
    // i, sm as a two's complement integer, in two steps: the integer absolute value here, the sign below.
    tti!(SfpAbs { imm: 0, src: 2, dest: 2, mode: SFPABS_INT });
    // y, the third step's result, which doubles as the overflow case's operand below.
    tti!(SfpMad { a: 0, b: 1, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    // i takes j's sign (copysgn): SFPSETSGN reads the sign from its `dest`, j, and writes the result over it.
    tti!(SfpSetSgn { imm: 0, src: 2, dest: 4, mode: SETSGN_FROM_DEST });
    tti!(SfpMad { a: 0, b: 1, c: LREG_PRGM1, dest: 2, mode: MAD_NONE });
    // The overflow case's result, y * inf: +inf, or a NaN.
    tti!(SfpMulI { imm: BF16_INFINITY, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 2, b: 1, c: LREG_PRGM0, dest: 2, mode: MAD_NONE });
    // |x|, in x's LReg: negative only for a NaN with its sign bit set.
    tti!(SfpAbs { imm: 0, src: 3, dest: 3, mode: SFPABS_FLOAT });
    tti!(SfpMad { a: 2, b: 1, c: LREG_ONE, dest: 2, mode: MAD_NONE });
    // v_if(abs_x >= 0.0f), as 0.0 <= abs_x.
    tti!(SfpLe { imm: 0, src: 3, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // e, the polynomial's biased exponent plus i.
    tti!(SfpExExp { imm: 0, src: 2, dest: 1, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 4, dest: 1, mode: IADD_CC_NONE });
    // v_if(e < 255): the lanes where e - 255 is negative. The difference goes to LReg 3, which nothing reads again.
    tti!(SfpIAdd { imm: MINUS_255, src: 1, dest: 3, mode: IADD_IMM });
    // y = setexp(r, e): e is copied over y in those lanes, and SFPSETEXP takes the exponent from its `dest`.
    tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
    tti!(SfpSetExp { imm: 0, src: 2, dest: 0, mode: SETEXP_NONE });
    // v_if(e < 1): underflow, subnormals included, gives zero.
    tti!(SfpIAdd { imm: MINUS_1, src: 1, dest: 1, mode: IADD_IMM });
    tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    // The three v_endif as one.
    tti!(ALL_LANES);
}

/// LReg 0, a float in [0, 256), to its value times 2^23 as an integer: the mantissa with its hidden bit, shifted left
/// by the exponent (_float_to_int32_for_exp_21f_ in ckernel_sfpu_exp.h; a copy, to merge with the exponential's
/// kernel). LReg 1 is used on the way.
#[inline(always)]
fn float_to_int32_for_exp_21f() {
    tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 1, dest: 0, mode: SFPSHFT_BY_LREG });
}

/// LReg 0, x, to 2^x rounded to BF16 (_sfpu_exp2_bf16_): x + 127 clamped to [0, 255] is the result's biased
/// exponent and, past the binary point, the fraction that the polynomial turns into the result's mantissa. The clamp
/// makes overflow +inf and underflow zero. LReg 1 to 3 are used on the way.
#[inline(always)]
fn exp2_bf16() {
    tti!(SfpAddI { imm: BF16_127, dest: 0, mode: MAD_NONE });
    // The clamp: the maximum with zero stays in LReg 0 (SFPSWAP's `a`), then the minimum with 255 goes there (its
    // `b`).
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: BF16_255 });
    tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
    tti!(SfpSwap { a: 1, b: 0, mode: SWAP_MIN_MAX });
    float_to_int32_for_exp_21f();
    // Read as a float, that integer has the integer part as its exponent field and the fraction, scaled by 2^23, as
    // its mantissa.
    tti!(SfpExExp { imm: 0, src: 0, dest: 2, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD9 });
    tti!(SfpCast { src: 0, dest: 0, mode: SFPCAST_SM32_TO_FP32_RNE });
    // c0 + frac * (c1 + frac * c2) (PolynomialEvaluator::eval).
    load_bits!(1, EXP_21F_BF16_C2);
    load_bits!(3, EXP_21F_BF16_C1);
    tti!(SfpMad { a: 0, b: 1, c: 3, dest: 1, mode: MAD_NONE });
    load_bits!(3, EXP_21F_BF16_C0);
    tti!(SfpMad { a: 0, b: 1, c: 3, dest: 1, mode: MAD_NONE });
    // setexp(frac, exponential_part): the exponent is copied to LReg 0, where SFPSETEXP reads it and puts the result.
    tti!(SfpMov { src: 2, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_NONE });
    // To the nearest BF16, for a store that truncates.
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 0, dest: 0, mode: STOCH_FP32_TO_BF16 });
}

/// LReg `$lreg` takes the FP32 bit pattern `$bits`, the high half and then the low half (exp2_held_load).
macro_rules! held_load {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Low16, imm: $bits & 0xffff });
    };
}

/// A whole BF16 tile to two to its power (calculate_exp2_bf16: calculate_exp2_held with Exp2Bf16Config, whose
/// polynomial is of degree two), a vector at a time, with every constant held in LReg 3 to 7 across the tile:
/// the factor on x, c2, 127, c1 and c0. The C++ kernel records the first vector's instructions in the replay buffer
/// and plays them for the others.
#[inline(never)]
fn calculate_bf16(iterations: u32) {
    held_load!(3, HELD_MULTIPLIER);
    held_load!(4, HELD_C2);
    held_load!(6, HELD_C1);
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: BF16_127 });
    held_load!(7, HELD_C0);
    for _ in 0..iterations {
        held_scale();
        held_reduce_head();
        held_reduce_tail();
        tti!(NEXT_VECTOR);
    }
}

/// A vector to LReg 0, times the factor plus 127 (exp2_held_scale).
#[inline(always)]
fn held_scale() {
    tti!(dst_load(0, 0));
    tti!(SfpMad { a: 0, b: 3, c: 5, dest: 0, mode: MAD_NONE });
    // The upper bound of the clamp, which the SFPSWAP that uses it overwrites; loading it here also covers
    // SFPMAD's latency.
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: BF16_255 });
}

/// LReg 0 clamped to [0, 255] and split: the integer part stays in LReg 0's exponent field, and the polynomial of
/// the fraction goes to LReg 1 (exp2_held_reduce_head at degree two). An SFPSWAP's or SFPMAD's result is read after
/// an SFPNOP.
#[inline(always)]
fn held_reduce_head() {
    tti!(SfpSwap { a: LREG_ZERO, b: 0, mode: SWAP_MAX_MIN });
    tti!(SfpNop);
    tti!(SfpSwap { a: 2, b: 0, mode: SWAP_MIN_MAX });
    tti!(SfpNop);
    // The value times 2^23 as an integer (the instructions of _float_to_int32_for_exp_21f_).
    tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_DEBIAS });
    tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD8 });
    tti!(SfpShft { imm: 0, src: 1, dest: 0, mode: SFPSHFT_BY_LREG });
    // Its mantissa, the fraction scaled by 2^23, as a float.
    tti!(SfpExMan { imm: 0, src: 0, dest: 1, mode: SFPEXMAN_PAD9 });
    tti!(SfpCast { src: 1, dest: 1, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpMad { a: 1, b: 4, c: 6, dest: 2, mode: MAD_NONE });
    tti!(SfpNop);
    tti!(SfpMad { a: 2, b: 1, c: 7, dest: 1, mode: MAD_NONE });
    tti!(SfpNop);
}

/// The polynomial's value with LReg 0's exponent, rounded to BF16 and stored (exp2_held_reduce_tail at degree two).
#[inline(always)]
fn held_reduce_tail() {
    tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_FROM_EXPONENT });
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 0, dest: 0, mode: STOCH_FP32_TO_BF16 });
    tti!(dst_store(0, 0));
}
