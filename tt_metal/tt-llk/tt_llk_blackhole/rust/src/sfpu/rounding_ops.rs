// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Rounding of a float tile to whole numbers (ckernel_sfpu_rounding_ops.h): floor, ceil, trunc, the fraction trunc
//! leaves, and round to the nearest whole number, ties to even. Of the C++ header's set, `round` is here for no
//! decimal places and an even count of vectors, and the stochastic rounding to BF16 is not here. The operations'
//! init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;

/// The width of an FP32 mantissa: a value with an exponent of 23 or more has no fraction bits (the 23 of the C++
/// header's _trunc_body_, and its ROUND_EVEN_INTEGER_EXP).
const MANTISSA_BITS: u32 = 23;

/// Every lane's flag set again, with the enabling of lanes by their flags left as it is (the C++ header's
/// `TTI_SFPENCC(0, 0, 0, 0)`, which ends its hand-written compares).
const ALL_FLAGS: SfpEnCc = SfpEnCc { imm: 0, dest: 0, mode: 0 };

/// LReg 1 takes LReg 0 truncated towards zero (_trunc_body_): LReg 0's bits under a mask that drops the fraction
/// bits its exponent leaves. Where |x| < 1 the mask is the sign bit alone, which gives a signed zero; where the
/// exponent is above 23 it stays all ones, as the value is whole already. LReg 2 and 3 are used on the way, and
/// LReg 0 keeps the value.
#[inline(always)]
fn trunc_body() {
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Int16, imm: MANTISSA_BITS });
    // The mask where the exponent is negative: 0x8000_0000.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: 0x8000 });
    // LReg 2 takes the exponent, and the lanes where it is negative are left out of what follows.
    tti!(SfpExExp { imm: 0, src: 0, dest: 2, mode: SFPEXEXP_CC_SGN | SFPEXEXP_CC_COMP });
    // The mask in the other lanes: 0xffff_ffff (the immediate sign-extended) ...
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Int16, imm: 0xffff });
    // ... shifted left by 23 - exponent, in the lanes where that is not negative.
    tti!(SfpIAdd { imm: 0, src: 3, dest: 2, mode: IADD_SUB | IADD_CC_GTE0 });
    // In this mode SFPSHFT2's immediate names the LReg shifted, and `src` the one that holds the amount.
    tti!(SfpShft2 { imm: 1, src: 2, dest: 1, mode: Shft2Mode::ShiftLReg });
    tti!(ALL_FLAGS);
    // The mask applied: LReg 1 &= LReg 0.
    tti!(SfpAnd { imm: 0, src: 0, dest: 1, mode: 0 });
}

/// LReg 1 takes LReg 0 rounded down to a whole number (_floor_body_): the truncation, less one where it is above
/// the value. LReg 2 and 3 are used on the way.
#[inline(always)]
fn floor_body() {
    trunc_body();
    tti!(SfpGt { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
    tti!(SfpMad { a: LREG_ONE, b: 1, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
    tti!(ALL_FLAGS);
}

/// LReg 1 takes LReg 0 rounded up to a whole number (_ceil_body_): the truncation, plus one where it is below the
/// value. LReg 2 and 3 are used on the way.
#[inline(always)]
fn ceil_body() {
    trunc_body();
    tti!(SfpGt { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
    tti!(SfpMad { a: LREG_ONE, b: 1, c: LREG_ONE, dest: 1, mode: MAD_NONE });
    tti!(ALL_FLAGS);
}

/// `iterations` vectors rounded down to whole numbers (_calculate_floor_).
pub fn floor(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        floor_body();
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors rounded up to whole numbers (_calculate_ceil_).
pub fn ceil(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        ceil_body();
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors truncated towards zero (_calculate_trunc_).
pub fn trunc(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        trunc_body();
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors to their fractions, `x - trunc(x)`, which have the sign of `x` (_calculate_frac_).
pub fn frac(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        trunc_body();
        // The subtraction as an add with the product negated: -(1 * trunc(x)) + x.
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: 0, dest: 1, mode: MAD_NEGATE_A });
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}

/// 2**23 and its negative, as BF16 immediates (ROUND_EVEN_SHIFT): for 0 <= x < 2**23, the sum x + 2**23 has no
/// fraction bits left, so the add rounds x to the nearest whole number, ties to even, and taking 2**23 off again
/// gives that number.
const ROUND_EVEN_SHIFT: u32 = 0x4b00; // 2**23
const NEG_ROUND_EVEN_SHIFT: u32 = 0xcb00; // -2**23

/// -23, as SFPIADD's 12-bit immediate.
const NEG_MANTISSA_BITS: u32 = (-(MANTISSA_BITS as i32) as u32) & 0xfff;

/// LReg 1 and LReg 0, a vector each, rounded to the nearest whole number, ties to even (_round_even_pair_): each
/// takes |v| + 2**23 - 2**23 with its own sign, where |v| < 2**23, and is whole already elsewhere. A step of one
/// vector is followed by the same step of the other, so no add waits for the result of the one in front of it.
/// LReg 2, 3 and 4 are used on the way.
#[inline(always)]
fn round_even_pair() {
    // |v|: LReg 3 for LReg 1, LReg 2 for LReg 0.
    tti!(SfpSetSgn { imm: 0, src: 1, dest: 3, mode: SETSGN_IMM });
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
    tti!(SfpAddI { imm: ROUND_EVEN_SHIFT, dest: 3, mode: MAD_NONE });
    tti!(SfpAddI { imm: ROUND_EVEN_SHIFT, dest: 2, mode: MAD_NONE });
    tti!(SfpAddI { imm: NEG_ROUND_EVEN_SHIFT, dest: 3, mode: MAD_NONE });
    tti!(SfpAddI { imm: NEG_ROUND_EVEN_SHIFT, dest: 2, mode: MAD_NONE });
    // In the lanes where LReg 1's exponent is below 23 (exponent - 23 is negative), it takes the rounded value
    // under its own sign.
    tti!(SfpExExp { imm: 0, src: 1, dest: 4, mode: SFPEXEXP_DEBIAS });
    tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: 4, dest: 4, mode: IADD_IMM });
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 1, mode: SETSGN_FROM_DEST });
    tti!(ALL_LANES);
    // The same for LReg 0; its exponent goes to LReg 3, which the first vector is done with.
    tti!(SfpExExp { imm: 0, src: 0, dest: 3, mode: SFPEXEXP_DEBIAS });
    tti!(SfpIAdd { imm: NEG_MANTISSA_BITS, src: 3, dest: 3, mode: IADD_IMM });
    tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
    tti!(ALL_LANES);
}

/// `iterations` vectors rounded to the nearest whole number, ties to even, two at a time (_calculate_round_).
///
/// `decimals` must be 0 and `iterations` even. The C++ kernel multiplies by 10**decimals before the rounding and by
/// 10**-decimals after it; with no decimal places both factors are 1.0 and the compiler leaves the two multiplies
/// out, which is the form here. Other values of `decimals` need the C++ header's table of powers of ten and the
/// multiplies, and an odd `iterations` needs its single-vector _round_even_ for the last vector.
pub fn round(iterations: u32, decimals: i32) {
    llk_assert!(decimals == 0);
    llk_assert!(iterations % 2 == 0);
    for _ in 0..iterations / 2 {
        tti!(dst_load(1, 0));
        tti!(dst_load(0, 1));
        round_even_pair();
        // Each store steps the row counter to the next vector, so the second is at offset 0 too and there is no
        // INCRWC.
        tti!(SfpStore { lreg: 1, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
        tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
}
