// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The derivative of tanh on a float tile (ckernel_sfpu_tanh_derivative.h), in the header's two forms: the legacy
//! one, `1 - lut(x)^2` with tanh taken from a six-segment table, and the accurate one, `sech^2(x)`.
use super::*;
use crate::llk::kernels::math_common;

// The legacy form -----------------------------------------------------------------------------------------------------

// The table of tanh_derivative_init: `|x|` breakpoints 0.5, 1, 1.5, 2 and 3, each segment a slope and an intercept
// in the table's FP16, two segments to an LReg with the first in the low half. A zero is written 0x7c00.
const LUT_SLOPES_01: u32 = 0x38b2_3b7f; // 0.93701171875, 0.5869140625
const LUT_INTERCEPTS_01: u32 = 0x31e2_7c00; // 0.0, 0.183837890625
const LUT_SLOPES_23: u32 = 0x2f28_346f; // 0.277099609375, 0.11181640625
const LUT_INTERCEPTS_23: u32 = 0x39ef_37e6; // 0.49365234375, 0.74169921875
const LUT_SLOPES_45: u32 = 0x7c00_27dc; // 0.03070068359375, 0.0
const LUT_INTERCEPTS_45: u32 = 0x3c00_3b40; // 0.90625, 1.0

/// The table `calculate` looks tanh up in: slopes to LReg 0 to 2, intercepts to LReg 4 to 6 (tanh_derivative_init).
/// Follows the frame's `init`. The LRegs must hold until the last `calculate`.
pub fn init() {
    load_bits!(0, LUT_SLOPES_01);
    load_bits!(4, LUT_INTERCEPTS_01);
    load_bits!(1, LUT_SLOPES_23);
    load_bits!(5, LUT_INTERCEPTS_23);
    load_bits!(2, LUT_SLOPES_45);
    load_bits!(6, LUT_INTERCEPTS_45);
}

/// `iterations` vectors to `1 - lut(x)^2`, with `init`'s table for tanh (_calculate_tanh_derivative_ with
/// `WITH_PRECOMPUTED_TANH` 0, the form the test runs).
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        // The lookup reads LReg 3.
        tti!(dst_load(3, 0));
        tti!(SfpLutFp32 { dest: 3, mode: SFPLUTFP32_FP16_6ENTRY_TABLE1 | SFPLUTFP32_SGN_RETAIN });
        // val * -val + 1
        tti!(SfpMad { a: 3, b: 3, c: LREG_ONE, dest: 3, mode: MAD_NEGATE_A });
        tti!(dst_store(3, 0));
        tti!(NEXT_VECTOR);
    }
}

// The accurate form ---------------------------------------------------------------------------------------------------

const SECH2_FLUSH_LIMIT_BF16: u32 = 0x4234; // 45.0 (SECH2_FLUSH_LIMIT)
// The split of -ln 2 for the range reduction, and the polynomial for exp(r) = 1 + r + r^2 (C2 + r (C3 + .. + r C6)).
const SECH2_INV_LN2: u32 = 0x3fb8_aa3b; // 1.4426950408889634
const SECH2_LN2_HI: u32 = 0xbf31_7000; // -0.693115234375, the high 13 bits of -ln 2
const SECH2_LN2_LO: u32 = 0xb805_fdf4; // -3.19461832987e-05, the rest of it
const SECH2_C2: u32 = 0x3eff_fffb; // 4.99999851e-1
const SECH2_C3: u32 = 0x3e2a_aa28; // 1.66664720e-1
const SECH2_C4: u32 = 0x3d2a_adad; // 4.16695364e-2
const SECH2_C5: u32 = 0x3c09_2f6e; // 8.37312452e-3
const SECH2_C6_FP16: u32 = 0x15a5; // 1.37805939e-3
const NEG_TWO_BF16: u32 = 0xc000; // -2.0
// 2^23 + 2^22: a float this large has no fraction bits, so adding it rounds to an integer.
const ROUND_BIAS_BF16: u32 = 0x4b40;
const NEG_ROUND_BIAS_BF16: u32 = 0xcb40;
const SIXTEENTH_BF16: u32 = 0x3d80; // 0.0625
const HALF_BF16: u32 = 0x3f00; // 0.5

/// The row counters to zero, and the exp polynomial's C2, C3 and C4 as the programmable constants
/// (tanh_derivative_sech2_init). Follows the frame's `init`.
pub fn sech2_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, SECH2_C2);
    set_prgm_float(LREG_PRGM1, SECH2_C3);
    set_prgm_float(LREG_PRGM2, SECH2_C4);
}

/// LReg 0, `a` in `[0, 45)`, to `4 exp(-2a)` in LReg 1 (sech2_exp4_neg2x): `-2a = k ln 2 + r`, the polynomial for
/// `exp(r)`, and `k + 2` added to its exponent. LReg 4, 3 and 2 hold `1 / ln 2` and the two parts of `-ln 2`;
/// LReg 5 and 6 are used on the way, and LReg 0 is not kept.
#[inline(always)]
fn sech2_exp4_neg2x() {
    // t = a * -2.
    tti!(SfpMulI { imm: NEG_TWO_BF16, dest: 0, mode: MAD_NONE });
    // k = t / ln 2 rounded to an integer, as a float in LReg 5 and as an integer in LReg 1
    // (_sfpu_round_to_nearest_int32_ of ckernel_sfpu_exp.h, its sum taking the product in): the sum with the bias,
    // less the bias as a float, and less the bias's bit pattern as an integer.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: ROUND_BIAS_BF16 });
    tti!(SfpMad { a: 0, b: 4, c: 1, dest: 6, mode: MAD_NONE });
    tti!(SfpMov { src: 6, dest: 5, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_ROUND_BIAS_BF16, dest: 5, mode: MAD_NONE });
    tti!(SfpIAdd { imm: 0, src: 6, dest: 1, mode: IADD_SUB | IADD_CC_NONE });
    // r = k * ln2_hi + t, then r = k * ln2_lo + r, in LReg 5.
    tti!(SfpMad { a: 5, b: 3, c: 0, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 2, c: 0, dest: 5, mode: MAD_NONE });
    // p = exp(r) in LReg 0, by Horner's rule from C6 down to the two ones.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: SECH2_C6_FP16 });
    load_bits!(6, SECH2_C5);
    tti!(SfpMad { a: 5, b: 0, c: 6, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 0, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 0, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 0, c: LREG_PRGM0, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 5, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
    // e = p's biased exponent + k + 2, in LReg 5.
    tti!(SfpExExp { imm: 0, src: 0, dest: 5, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 1, dest: 5, mode: IADD_CC_NONE });
    tti!(SfpIAdd { imm: 2, src: 5, dest: 5, mode: IADD_IMM | IADD_CC_NONE });
    // The result is zero, and where e > 0 (0 - e is negative) p with e as its exponent: a smaller one is flushed.
    // The compare works on a copy of e, the zero is written to every lane, and e comes back in the lanes left.
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
    tti!(SfpMov { src: 5, dest: 1, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: 1, mode: IADD_SUB });
    tti!(SfpMov { src: LREG_ZERO, dest: 1, mode: MOV_ALL_LANES });
    tti!(SfpMov { src: 5, dest: 1, mode: MOV_NONE });
    tti!(SfpSetExp { imm: 0, src: 0, dest: 1, mode: SETEXP_NONE });
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
}

/// `iterations` vectors to `sech^2(x) = 4e / (1 + e)^2` with `e = exp(-2|x|)` (calculate_tanh_derivative_sech2),
/// after `sech2_init`. For a 16-bit Dst the result is rounded to BF16. From `|x|` of 45 on, and for a NaN, the
/// result is zero.
pub fn calculate_sech2(iterations: u32, is_fp32_dest_acc_en: bool) {
    // The range reduction's constants stay in LReg 4, 3 and 2 for the whole call.
    load_bits!(4, SECH2_INV_LN2);
    load_bits!(3, SECH2_LN2_HI);
    load_bits!(2, SECH2_LN2_LO);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // a = |x|, by clearing the sign bit.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        // Where a < 45.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: SECH2_FLUSH_LIMIT_BF16 });
        tti!(SfpGt { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
        // e4 = 4e, in LReg 1.
        sech2_exp4_neg2x();

        // q = e4 / 16 + 0.5 in LReg 0, and what its rounding lost, q_lo = e4 / 16 + (0.5 - q), in LReg 5.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: SIXTEENTH_BF16 });
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: HALF_BF16 });
        tti!(SfpMad { a: 1, b: 0, c: 5, dest: 0, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: SIXTEENTH_BF16 });
        tti!(SfpMov { src: 0, dest: 6, mode: MOV_NEGATE });
        tti!(SfpAddI { imm: HALF_BF16, dest: 6, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 5, c: 6, dest: 5, mode: MAD_NONE });
        // den = e4 * q + 1, which is (1 + e)^2, in LReg 6, and what its rounding lost: den_lo =
        // e4 * q + (1 - den), then den_lo = e4 * q_lo + den_lo, in LReg 5. The SFPADD gives 1 - den: its product,
        // 1 * den, negated.
        tti!(SfpMad { a: 1, b: 0, c: LREG_ONE, dest: 6, mode: MAD_NONE });
        tti!(SfpAdd { a: LREG_ONE, b: 6, c: LREG_ONE, dest: 7, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 1, b: 0, c: 7, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 5, c: 0, dest: 5, mode: MAD_NONE });
        // y = 1 / den in LReg 0: the SFPU's estimate, and two Newton steps y = y * (1 - den * y) + y.
        tti!(SfpARecip { src: 6, dest: 0, mode: RecipMode::Recip });
        tti!(SfpMad { a: 6, b: 0, c: LREG_ONE, dest: 7, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 0, b: 7, c: 0, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 6, b: 0, c: LREG_ONE, dest: 7, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 0, b: 7, c: 0, dest: 0, mode: MAD_NONE });
        // q0 = e4 * y in LReg 7, and its residual w = e4 - q0 * den, then w = w - q0 * den_lo, in LReg 5.
        tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 7, mode: MAD_NONE });
        tti!(SfpMad { a: 7, b: 6, c: 1, dest: 6, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: 7, b: 5, c: 6, dest: 5, mode: MAD_NEGATE_A });
        // The result is zero in every lane, and w * y + q0 in the lanes of the condition.
        tti!(SfpMov { src: LREG_ZERO, dest: 1, mode: MOV_ALL_LANES });
        tti!(SfpMad { a: 5, b: 0, c: 7, dest: 1, mode: MAD_NONE });
        tti!(ALL_LANES);

        if is_fp32_dest_acc_en {
            tti!(dst_store(1, 0));
        } else {
            // To the nearest BF16: the store truncates.
            tti!(nearest_bf16(1, 0));
            tti!(dst_store(0, 0));
        }
        tti!(NEXT_VECTOR);
    }
}
