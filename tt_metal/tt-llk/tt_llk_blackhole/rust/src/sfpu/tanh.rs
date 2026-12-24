// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Tanh of a float tile (ckernel_sfpu_tanh.h), in the header's three forms: a six-segment table in approximation
//! mode; else, for a 32-bit Dst, `t / (t + 1)` with `t = expm1(|2x|) / 2`; and for a 16-bit Dst a degree-6
//! polynomial in `|x|`, clamped to 1 and rounded to BF16.
use super::*;
use crate::llk::kernels::math_common;

// The table of tanh_init's approximation mode: `|x|` breakpoints 0.5, 1, 1.5, 2 and 3, each segment a slope and an
// intercept in the table's FP16, two segments to an LReg with the first in the low half. A zero is written 0x7c00.
const LUT_SLOPES_01: u32 = 0x389c_3bb2; // 0.96191406, 0.57617188
const LUT_INTERCEPTS_01: u32 = 0x322c_7c00; // 0.0, 0.192871094
const LUT_SLOPES_23: u32 = 0x2e2c_3498; // 0.28710938, 0.0964355469
const LUT_INTERCEPTS_23: u32 = 0x3a25_37b6; // 0.48193359, 0.76806641
const LUT_SLOPES_45: u32 = 0x7c00_2900; // 0.0390625, 0.0
const LUT_INTERCEPTS_45: u32 = 0x3c00_3b10; // 0.8828125, 1.0

// The accurate form's range reduction, and its polynomial for expm1(f) = f + f^2 (C2 + f (C3 + .. + f C7)).
const TWO_LOG2_E: u32 = 0x4038_aa3b; // 2 * 1.442695
const NEG_LN2: u32 = 0xbf31_7218; // -0.6931471805599453
const EXPM1_C2_BF16: u32 = 0x3f00; // 0.5
const EXPM1_C3: u32 = 0x3e2a_aaae; // 1.666667163e-1
const EXPM1_C4: u32 = 0x3d2a_aacf; // 4.166680202e-2
const EXPM1_C5_FP16: u32 = 0x2044; // 8.331298828e-3
const EXPM1_C6_FP16: u32 = 0x15b5; // 1.393318176e-3
const EXPM1_C7_BF16: u32 = 0x394f; // 1.974105835e-04
const NEG_HALF_BF16: u32 = 0xbf00; // -0.5

// The polynomial form: tanh(x) for x >= 0 is x (C1 + x (C2 + x (C3 + x (C4 + x (C5 + x C6))))).
const POLY_C1: u32 = 0x3f7f_bec0; // 0.999004364013671875 (TANH_POLY_C1)
const POLY_C2: u32 = 0x3cfd_1ca0; // 3.0897438526153564453125e-2 (TANH_POLY_C2)
const POLY_C3: u32 = 0xbefa_66db; // -0.4890659749507904052734375 (TANH_POLY_C3)
const POLY_C4: u32 = 0x3e90_5782; // 0.281917631626129150390625
const POLY_C5: u32 = 0xbd88_7f48; // -6.6649019718170166015625e-2
const POLY_C6: u32 = 0x3bc0_919e; // 5.876733921468257904052734375e-3

/// The row counters to zero, and what `calculate` with the same two arguments reads (tanh_init): in approximation
/// mode the table, slopes in LReg 0 to 2 and intercepts in LReg 4 to 6, which must hold until the last `calculate`;
/// else the programmable constants, the accurate form's `2 log2(e)`, `-ln 2` and C3 for a 32-bit Dst, the
/// polynomial's C6, C5 and C4 for a 16-bit one. Follows the frame's `init`.
pub fn init(approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if approximation_mode {
        load_bits!(0, LUT_SLOPES_01);
        load_bits!(4, LUT_INTERCEPTS_01);
        load_bits!(1, LUT_SLOPES_23);
        load_bits!(5, LUT_INTERCEPTS_23);
        load_bits!(2, LUT_SLOPES_45);
        load_bits!(6, LUT_INTERCEPTS_45);
    } else if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM0, TWO_LOG2_E);
        set_prgm_float(LREG_PRGM1, NEG_LN2);
        set_prgm_float(LREG_PRGM2, EXPM1_C3);
    } else {
        set_prgm_float(LREG_PRGM0, POLY_C6);
        set_prgm_float(LREG_PRGM1, POLY_C5);
        set_prgm_float(LREG_PRGM2, POLY_C4);
    }
}

/// LReg 1, `x`, to `tanh(x)` (_sfpu_tanh_fp32_accurate_): with `t = expm1(|2x|) / 2`, the quotient `t / (t + 1)` under
/// `x`'s sign. LReg 0 and 2 to 6 are used on the way.
#[inline(always)]
fn tanh_fp32_accurate() {
    // j = x * 2 log2(e) and a = x + x.
    tti!(SfpMul { a: 1, b: LREG_PRGM0, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    tti!(SfpAdd { a: LREG_ONE, b: 1, c: 1, dest: 3, mode: MAD_NONE });
    // i = round(|j|), held to [0, 255]: an integer in LReg 2, and as a float, the new j, in LReg 4.
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 2, dest: 2, mode: STOCH_FP32_TO_UINT8 });
    tti!(SfpCast { src: 2, dest: 4, mode: SFPCAST_SM32_TO_FP32_RNE });
    // a = |a|, and f = a - j ln 2 in LReg 4.
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 3, mode: SETSGN_IMM });
    tti!(SfpMad { a: 4, b: LREG_PRGM1, c: 3, dest: 4, mode: MAD_NONE });

    // expm1(f) in LReg 0: C7 down to C2 by Horner's rule, each coefficient loaded the shortest way it has.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: EXPM1_C7_BF16 });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: EXPM1_C6_FP16 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: EXPM1_C5_FP16 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    load_bits!(5, EXPM1_C4);
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    // s = f * f, in LReg 5.
    tti!(SfpMul { a: 4, b: 4, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: EXPM1_C2_BF16 });
    tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
    // e = i + 126, the exponent of 2^(i - 1), over the 0.5 in LReg 6.
    tti!(SfpIAdd { imm: 126, src: 2, dest: 6, mode: IADD_IMM | IADD_CC_NONE });
    // r = r * s + f.
    tti!(SfpMad { a: 0, b: 5, c: 4, dest: 0, mode: MAD_NONE });
    // scale = 2^(i - 1) in LReg 4: zero with its exponent set to e.
    tti!(SfpMov { src: 6, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpSetExp { imm: 0, src: LREG_ZERO, dest: 4, mode: SETEXP_NONE });
    // bias0 = scale - 0.5 in LReg 5.
    tti!(SfpMov { src: 4, dest: 5, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: NEG_HALF_BF16, dest: 5, mode: MAD_NONE });
    // a's bit pattern less one: an infinity becomes finite, and a NaN stays one or becomes an infinity. So
    // y = a * 0 + 1 below is 1, the saturated result, for every x but a NaN, and a NaN for a NaN.
    tti!(SfpIAdd { imm: imm12(-1), src: 3, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
    // x0 = r * scale + bias0, which is t, in LReg 0.
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 3, b: LREG_ZERO, c: LREG_ONE, dest: 3, mode: MAD_NONE });
    // x1 = x0 + 1 in LReg 4.
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: 4, mode: MAD_NONE });

    // Where i < 61 (beyond, the quotient is 1 to the last bit, and y stays).
    tti!(SfpIAdd { imm: imm12(-61), src: 2, dest: 2, mode: IADD_IMM });
    // rcp = 1 / x1, the SFPU's estimate and one Newton step, in LReg 2; y = x meanwhile.
    tti!(SfpARecip { src: 4, dest: 2, mode: RecipMode::Recip });
    tti!(SfpMad { a: 4, b: 2, c: LREG_ONE, dest: 5, mode: MAD_NEGATE_A });
    tti!(SfpMov { src: 1, dest: 3, mode: MOV_NONE });
    tti!(SfpMad { a: 2, b: 5, c: 2, dest: 2, mode: MAD_NONE });
    // y0 = x0 * rcp in LReg 5, and its residual t = x0 - x1 * y0 in LReg 0.
    tti!(SfpMul { a: 0, b: 2, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpExExp { imm: 0, src: 1, dest: 6, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpMad { a: 4, b: 5, c: 0, dest: 0, mode: MAD_NEGATE_A });
    // And of those lanes, where x's biased exponent is at least 115 (below 2^-12, tanh(x) rounds to x):
    // y = t * rcp + y0. The inner condition only narrows the outer one and both end together, so the compiler keeps
    // no copy of the flags.
    tti!(SfpIAdd { imm: imm12(-115), src: 6, dest: 6, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMad { a: 0, b: 2, c: 5, dest: 3, mode: MAD_NONE });
    tti!(ALL_LANES);

    // y under x's sign.
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 1, mode: SETSGN_FROM_DEST });
}

/// The LRegs a pair of vectors goes through in `polynomial_x2!`.
struct PairLRegs {
    /// The two vectors, and in the end their results.
    x0: u32,
    x1: u32,
    /// Their absolute values.
    a0: u32,
    a1: u32,
    /// The two polynomials as they build up.
    r0: u32,
    r1: u32,
    /// The first polynomial's last product.
    y0: u32,
    /// C1, loaded before the first pair.
    c1: u32,
}

/// How many times the C++ loop over the pairs is unrolled (`#pragma GCC unroll 4`): a call of at most this many pairs
/// is straight-line code there, and the compiler allots its LRegs otherwise than in a loop.
const UNROLL: u32 = 4;

/// The compiler's allocation where the pairs are a loop (a tile: 16 pairs).
const LOOPED: PairLRegs = PairLRegs { x0: 4, x1: 2, a0: 6, a1: 5, r0: 1, r1: 0, y0: 1, c1: 3 };
/// Its allocation where they are straight-line code (a face: 4 pairs): for every pair but the last, and for the last,
/// whose first polynomial ends in C1's LReg, free by then.
const UNROLLED: PairLRegs = PairLRegs { x0: 4, x1: 3, a0: 6, a1: 5, r0: 2, r1: 0, y0: 2, c1: 1 };
const UNROLLED_LAST: PairLRegs = PairLRegs { x0: 3, x1: 2, a0: 5, a1: 4, r0: 6, r1: 0, y0: 1, c1: 1 };

/// The row counter past a pair of vectors.
const NEXT_PAIR: IncRwc = IncRwc { cr: 0, d: 4, b: 0, a: 0 };

/// The two vectors at the row counter to their tanh, rounded to BF16, and the counter past them
/// (_sfpu_tanh_polynomial_x2_ and the body of calculate_tanh's loop around it): the polynomial on `|x|`, the minimum
/// with 1, `x`'s sign. The two go through the polynomial in step, in the LRegs `$l` (a `PairLRegs`) names; C3 and C2
/// pass through LReg 7.
macro_rules! polynomial_x2 {
    ($l:expr) => {
        tti!(dst_load($l.x0, 0));
        tti!(dst_load($l.x1, 1));
        tti!(SfpAbs { imm: 0, src: $l.x0, dest: $l.a0, mode: SFPABS_FLOAT });
        tti!(SfpAbs { imm: 0, src: $l.x1, dest: $l.a1, mode: SFPABS_FLOAT });
        // r = C6 * a + C5, then r = r * a + the next coefficient down to C1.
        tti!(SfpMad { a: LREG_PRGM0, b: $l.a0, c: LREG_PRGM1, dest: $l.r0, mode: MAD_NONE });
        tti!(SfpMad { a: LREG_PRGM0, b: $l.a1, c: LREG_PRGM1, dest: $l.r1, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r0, b: $l.a0, c: LREG_PRGM2, dest: $l.r0, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r1, b: $l.a1, c: LREG_PRGM2, dest: $l.r1, mode: MAD_NONE });
        load_bits!(7, POLY_C3);
        tti!(SfpMad { a: $l.r0, b: $l.a0, c: 7, dest: $l.r0, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r1, b: $l.a1, c: 7, dest: $l.r1, mode: MAD_NONE });
        load_bits!(7, POLY_C2);
        tti!(SfpMad { a: $l.r0, b: $l.a0, c: 7, dest: $l.r0, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r1, b: $l.a1, c: 7, dest: $l.r1, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r0, b: $l.a0, c: $l.c1, dest: $l.r0, mode: MAD_NONE });
        tti!(SfpMad { a: $l.r1, b: $l.a1, c: $l.c1, dest: $l.r1, mode: MAD_NONE });
        tti!(SfpMul { a: $l.r0, b: $l.a0, c: LREG_ZERO, dest: $l.y0, mode: MAD_NONE });
        tti!(SfpMul { a: $l.r1, b: $l.a1, c: LREG_ZERO, dest: $l.r1, mode: MAD_NONE });
        // The minimum with 1 (SFPSWAP's `b` takes it; the constant LReg is not written), then x's sign, in x's LReg.
        tti!(SfpSwap { a: LREG_ONE, b: $l.y0, mode: SWAP_MIN_MAX });
        tti!(SfpSetSgn { imm: 0, src: $l.y0, dest: $l.x0, mode: SETSGN_FROM_DEST });
        tti!(SfpSwap { a: LREG_ONE, b: $l.r1, mode: SWAP_MIN_MAX });
        tti!(SfpSetSgn { imm: 0, src: $l.r1, dest: $l.x1, mode: SETSGN_FROM_DEST });
        // To the nearest BF16: the store truncates.
        tti!(nearest_bf16($l.x0, $l.x0));
        tti!(nearest_bf16($l.x1, $l.x1));
        tti!(dst_store($l.x0, 0));
        tti!(dst_store($l.x1, 1));
        tti!(NEXT_PAIR);
    };
}

/// `iterations` vectors to their tanh (calculate_tanh), after `init` with the same `approximation_mode` and
/// `is_fp32_dest_acc_en`.
///
/// The polynomial form takes the vectors two at a time, and `iterations` must be even: the C++ kernel takes the last
/// vector of an odd count through _sfpu_tanh_polynomial_ alone, which no launch of the test does. Its LRegs are the
/// compiler's for a tile in one call and for a face in one call; another count is given one or the other.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    if approximation_mode {
        for _ in 0..iterations {
            // The lookup reads LReg 3.
            tti!(dst_load(3, 0));
            tti!(SfpLutFp32 { dest: 3, mode: SFPLUTFP32_FP16_6ENTRY_TABLE1 | SFPLUTFP32_SGN_RETAIN });
            tti!(dst_store(3, 0));
            tti!(NEXT_VECTOR);
        }
    } else if is_fp32_dest_acc_en {
        for _ in 0..iterations {
            tti!(dst_load(1, 0));
            tanh_fp32_accurate();
            tti!(dst_store(1, 0));
            tti!(NEXT_VECTOR);
        }
    } else {
        llk_assert!(iterations % 2 == 0);
        let pairs = iterations / 2;
        if pairs > UNROLL {
            load_bits!(LOOPED.c1, POLY_C1);
            for _ in 0..pairs {
                polynomial_x2!(LOOPED);
            }
        } else if pairs > 0 {
            load_bits!(UNROLLED.c1, POLY_C1);
            for _ in 1..pairs {
                polynomial_x2!(UNROLLED);
            }
            polynomial_x2!(UNROLLED_LAST);
        }
    }
}
