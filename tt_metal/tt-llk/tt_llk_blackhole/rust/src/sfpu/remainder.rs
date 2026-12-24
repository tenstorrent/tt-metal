// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The remainder of a float tile's division by one divisor, with the sign of the divisor: Python's `%`
//! (ckernel_sfpu_remainder.h). Of the C++ header's set this is the float kernel; its remainder of 32-bit unsigned
//! integers by a scalar is not here.
//!
//! With `s` the divisor's magnitude and `v` a value's, the quotient is `v * (1 / s)` with its fraction bits shifted
//! out and back in as zeros, less one where that came out above the product, and `v - quotient * s` is the remainder
//! of the magnitudes. Where it is not zero, it becomes `s - v` for a negative value, and the divisor is added to it
//! for a negative divisor: the result lies between zero and the divisor. `s` then comes off, up to ten times, while
//! the result is at or above it.
use super::*;
use crate::llk::kernels::math_common;

/// The width of an FP32 mantissa: a float with an exponent of 23 or more has no fraction bits. Here negated, as
/// SFPIADD's 12-bit immediate: `exp - 23`.
const NEG_MANTISSA_BITS: u32 = (-23i32 as u32) & 0xfff;

/// A quiet NaN, 0x7fc0_0000, as a BF16 immediate (`std::numeric_limits<float>::quiet_NaN()`): the result of a
/// division by zero.
const QUIET_NAN: u32 = 0x7fc0;

/// How many times the divisor comes off a remainder that is still at or above it (the C++ kernel's `iter`).
const ITER: u32 = 10;

/// sfpi's `shft(vUInt, vInt)`: `dest` shifted by the amount in `src`, to the left where the amount is positive and
/// to the right where it is negative, zeros coming in.
const SHIFT_BY_LREG: u32 = 0;

/// The flag stack under a condition inside another: SFPPUSHC keeps the lanes the outer one has on, SFPCOMPC turns
/// the lanes of the compare before it off and the others of those kept on (sfpi's `v_elseif` and `v_else`), and
/// SFPPOPC ends the inner condition.
const PUSH_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 };
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };
const POP_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 };

/// `s`, the divisor's magnitude, and `recip_val`, its reciprocal's: the LRegs that hold them for the whole call.
/// The divisor itself, the C++ kernel's `value_tmp`, is read where `init` put it, in `LREG_PRGM0`.
const S: u32 = 1;
const RECIP_VAL: u32 = 2;

/// The row counters to zero, and the divisor `value` and its reciprocal `recip`, FP32 bit patterns, as the first
/// two programmable constants (init_remainder). Follows the frame's `init`.
pub fn init(value: u32, recip: u32) {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, value);
    set_prgm_float(LREG_PRGM1, recip);
}

/// `iterations` vectors to their remainder of the division by the divisor `init` set, with the divisor's sign
/// (calculate_remainder); NaN where the divisor is zero.
///
/// LReg 3 holds the value and LReg 4 its magnitude `v`; LReg 0 holds `exp`, then the quotient, then the remainder
/// and the result; LReg 5 and 6 are the truncation's, and LReg 5 then holds the product the quotient is compared
/// with.
///
/// Not inlined: the frame calls an operation from two places, and inlined there the kernel is in the image twice.
#[inline(never)]
pub fn calculate(iterations: u32) {
    tti!(SfpAbs { imm: 0, src: LREG_PRGM0, dest: S, mode: SFPABS_FLOAT });
    tti!(SfpAbs { imm: 0, src: LREG_PRGM1, dest: RECIP_VAL, mode: SFPABS_FLOAT });
    for _ in 0..iterations {
        tti!(dst_load(3, 0));
        // v = |val|
        tti!(SfpAbs { imm: 0, src: 3, dest: 4, mode: SFPABS_FLOAT });
        // exp = exexp(v * recip_val), and v_if (exp < 0): SFPEXEXP itself flags the lanes of a negative exponent.
        // That branch's `quotient = 0.0f` comes further down.
        tti!(SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpExExp { imm: 0, src: 0, dest: 0, mode: SFPEXEXP_DEBIAS | SFPEXEXP_CC_SGN });
        // v_elseif (exp < 23), as a condition inside the first one's else: of the other lanes, those where exp - 23
        // is negative.
        tti!(OTHER_LANES);
        tti!(PUSH_LANES);
        tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: 0, dest: 5, mode: IADD_IMM });
        // The bits of v * recip_val shifted by exp - 23, which is to the right by the count of its fraction bits.
        // The compiler works the product and exp - 23 out again for each use.
        tti!(SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
        tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: 0, dest: 5, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpShft { imm: 0, src: 5, dest: 6, mode: SHIFT_BY_LREG });
        // 0 - (exp - 23), the amount of the shift back.
        tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: 0, dest: 5, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: 5, mode: IADD_SUB | IADD_CC_NONE });
        // The quotient takes LReg 0, which exp leaves: the first branch's 0.0 in every lane, flagged or not, and
        // then this branch's value in its lanes.
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: 6, dest: 0, mode: MOV_NONE });
        tti!(SfpShft { imm: 0, src: 5, dest: 0, mode: SHIFT_BY_LREG });
        // v_else: quotient = v * recip_val, which has no fraction bits.
        tti!(OTHER_LANES);
        tti!(SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // v_endif
        tti!(POP_LANES);
        tti!(ALL_LANES);
        // v_if (quotient > v * recip_val) { quotient = quotient - 1 }, the subtraction as 1.0 * quotient + -1.0.
        tti!(SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
        tti!(SfpGt { imm: 0, src: 5, dest: 0, mode: SFPCMP_SET_CC });
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_NEG_ONE, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        // v = v - quotient * s
        tti!(SfpMad { a: 0, b: S, c: 4, dest: 0, mode: MAD_NEGATE_A });
        // v_if (val < 0 && v != 0) { v = s - v }: the first compare as 0.0 > val, the subtraction as -(1.0 * v) + s.
        tti!(SfpGt { imm: 0, src: 3, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: S, dest: 0, mode: MAD_NEGATE_A });
        tti!(ALL_LANES);
        // v_if (value_tmp < 0 && v != 0) { v = v + value_tmp }
        tti!(SfpGt { imm: 0, src: LREG_PRGM0, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_PRGM0, dest: 0, mode: MAD_NONE });
        // v = copysgn(v, value_tmp): v moves to LReg 3, which the value leaves, and comes back under the sign of the
        // divisor, copied to LReg 0. The first move is to every lane, and the compiler has it ahead of the v_endif.
        tti!(SfpMov { src: 0, dest: 3, mode: MOV_ALL_LANES });
        tti!(ALL_LANES);
        tti!(SfpMov { src: LREG_PRGM0, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpSetSgn { imm: 0, src: 3, dest: 0, mode: SETSGN_FROM_DEST });
        // v_if (s == 0) { v = NaN }
        tti!(SfpSetCc { imm: 0, src: S, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
        tti!(ALL_LANES);
        for _ in 0..ITER {
            // v_if (v >= s) { v = v - s }: the compare as s <= v, the subtraction as -(1.0 * s) + v.
            tti!(SfpLe { imm: 0, src: 0, dest: S, mode: SFPCMP_SET_CC });
            tti!(SfpAdd { a: LREG_ONE, b: S, c: 0, dest: 0, mode: MAD_NEGATE_A });
            tti!(ALL_LANES);
        }
        // v_if (abs(v) - s == 0.0f) { v = 0.0f }
        tti!(SfpAbs { imm: 0, src: 0, dest: 3, mode: SFPABS_FLOAT });
        tti!(SfpAdd { a: LREG_ONE, b: S, c: 3, dest: 3, mode: MAD_NEGATE_A });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
