// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Softsign of a float tile, `x / (1 + |x|)` (ckernel_sfpu_softsign.h).
//!
//! The reciprocal is ckernel_sfpu_recip.h's, for one vector: `reciprocal_init` and `reciprocal` below are that
//! header's sfpu_reciprocal_init and sfpu_reciprocal, kept here until the header has a file of its own.
use super::*;
use crate::llk::kernels::math_common;

/// 2.0, the constant of a Newton-Raphson step, `y * (2 - x * y)`.
const TWO: u32 = 0x4000_0000;

/// -0.0, as BF16.
const NEG_ZERO_BF16: u32 = 0x8000;

/// The constant `reciprocal` reads, 2.0 in programmable constant 0 (sfpu_reciprocal_init); the approximation alone
/// needs none.
#[inline(always)]
fn reciprocal_init(approximate: bool) {
    if !approximate {
        set_prgm_float(LREG_PRGM0, TWO);
    }
}

/// LReg `Y` takes the reciprocal of LReg `X` (sfpu_reciprocal, which is sfpu_reciprocal_iter with no Newton-Raphson
/// step when `approximate` and with two otherwise): SFPARECIP's approximation, then the steps. The steps need
/// `reciprocal_init(false)`, leave `X` without the input, and use LReg `Y1` and `T` on the way.
///
/// A step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where the
/// input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the approximation (an
/// infinity or a zero).
#[inline(always)]
fn reciprocal<const X: u32, const Y: u32, const Y1: u32, const T: u32>(approximate: bool) {
    tti!(SfpARecip { src: X, dest: Y, mode: RecipMode::Recip });
    if !approximate {
        tti!(SfpMad { a: X, b: Y, c: LREG_PRGM0, dest: T, mode: MAD_NEGATE_C });
        // The -0.0 of the first step's `- 0.0`; the step's result takes its LReg.
        tti!(SfpLoadI { lreg: Y1, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        // The first step is made in every lane, into `Y1`.
        tti!(SfpMad { a: T, b: Y, c: Y1, dest: Y1, mode: MAD_NEGATE_A });
        // Lanes where `t < 0`, as `0 > t`: the compare is issued between the SFPMAD and the first reader of its result.
        tti!(SfpGt { imm: 0, src: T, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // The second step's `-t`, as `2 - x * y1`, in the input's LReg.
        tti!(SfpMad { a: X, b: Y1, c: LREG_PRGM0, dest: X, mode: MAD_NEGATE_A });
        // The second step's -0.0, in the LReg the first `t` leaves free.
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: Y1, b: X, c: T, dest: Y, mode: MAD_NONE });
        tti!(ALL_LANES);
    }
}

/// The row counters to zero, and the reciprocal's constant (init_softsign). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    reciprocal_init(approximation_mode);
}

/// `iterations` vectors to `x / (1 + |x|)` (calculate_softsign): the reciprocal of `|x| + 1`, times `x`. With
/// `approximation_mode` the reciprocal is SFPARECIP's alone.
pub fn calculate(approximation_mode: bool, iterations: u32) {
    // The value, `|x| + 1` and its reciprocal.
    const V: u32 = 2;
    const X: u32 = 0;
    const Y: u32 = 1;
    for _ in 0..iterations {
        tti!(dst_load(V, 0));
        tti!(SfpAbs { imm: 0, src: V, dest: X, mode: SFPABS_FLOAT });
        tti!(SfpAdd { a: LREG_ONE, b: X, c: LREG_ONE, dest: X, mode: MAD_NONE });
        reciprocal::<X, Y, 3, 4>(approximation_mode);
        tti!(SfpMul { a: V, b: Y, c: LREG_ZERO, dest: V, mode: MAD_NONE });
        tti!(dst_store(V, 0));
        tti!(NEXT_VECTOR);
    }
}
