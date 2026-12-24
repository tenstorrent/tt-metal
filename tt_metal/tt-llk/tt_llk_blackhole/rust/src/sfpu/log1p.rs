// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_log1p.h, which carries this notice:
//
// The log1p(x) code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2023, Norbert Juffa
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
// this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! `ln(1 + x)` of a float tile (ckernel_sfpu_log1p.h).
//!
//! With `u = 1 + x` taken as `2^k * t`, `t` in [0.75, 1.5), the result is `k * ln(2) + log1p(m)` for `m = t - 1`,
//! as in `log`, whose polynomials and constants these are. `m` is not taken from `u`, whose sum has lost `x`'s low
//! bits, but from `x`: `m = 2^-k * x + (2^-k - 1)`. `k` is carried as `e = k << 23`, so both terms come from
//! integer subtracts of `e`. A `u` below zero gives NaN, zero gives -infinity, and +infinity and NaN give
//! themselves.
use super::log::{
    self, FP32_P5_FP16, FP32_P6_FP16, FP32_P7_FP16, FP32_P8_FP16, FP32_P9_FP16, FP32_P10_FP16, NAN_BF16, NEG_HALF_BF16,
    NEG_QUARTER_BF16, THREE_QUARTERS_BF16, horner_fp16,
};
use super::*;

// Values exact as BF16, each the 16 bits of the SFPLOADI that loads it.
const NEG_FOUR_BF16: u32 = 0xc080; // -4.0
const INFINITY_BF16: u32 = 0x7f80; // +infinity

/// The row counters to zero, and the constants `calculate` reads from the programmable LRegs (log1p_init, which
/// is log_init word for word): `ln(2) * 2^-23`, and two coefficients of the polynomial that fits the Dst format.
/// Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    log::init(is_fp32_dest_acc_en);
}

/// A form calculate_log1p_fp32 compiles to: the polynomial, and the LRegs sfpi keeps the body's values in, which
/// differ between the two. In both, LReg 4 holds `x` and then -4, LReg 0 holds `r`, and LReg 5 holds
/// `s' = -4 * 2^-k`.
struct Form {
    /// The polynomial for a 32-bit Dst, and no rounding of the result to BF16.
    fp32: bool,
    /// `u`.
    u: u32,
    /// `e`, then `e_float` with `e`'s sign.
    e: u32,
    /// `m`, then +infinity and what the test against it leaves.
    m: u32,
    /// -0.25.
    neg_quarter: u32,
    /// `t = 2^-k - 1`, then `s = m * m`; between the two, with a 32-bit Dst, the coefficients loaded where they
    /// are used.
    t: u32,
    /// `|e|`, then `e_float`.
    abs_e: u32,
}

const FP32_FORM: Form = Form { fp32: true, u: 3, e: 2, m: 1, neg_quarter: 4, t: 4, abs_e: 5 };
const BF16_FORM: Form = Form { fp32: false, u: 2, e: 1, m: 3, neg_quarter: 6, t: 5, abs_e: 4 };

/// The vector at the row counter to `ln(1 + x)`, in form `$f` (calculate_log1p's loop body around
/// calculate_log1p_fp32).
macro_rules! log1p_vector {
    ($f:expr) => {
        tti!(dst_load(4, 0));
        // u = 1 * x + 1.
        tti!(SfpAdd { a: LREG_ONE, b: 4, c: LREG_ONE, dest: $f.u, mode: MAD_NONE });
        // r = NaN, which the lanes with u below zero keep.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
        // v_if (u >= 0), as 0 <= u.
        tti!(SfpLe { imm: 0, src: $f.u, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // e = the bits of u less the bits of 0.75, mantissa cleared.
        tti!(SfpLoadI { lreg: $f.e, format: ImmFormat::Bf16, imm: THREE_QUARTERS_BF16 });
        tti!(SfpIAdd { imm: 0, src: $f.u, dest: $f.e, mode: IADD_SUB | IADD_CC_NONE });
        tti!(SfpSetMan { imm: 0, src: $f.e, dest: $f.e, mode: SFPSETMAN_IMM });
        // m = the bits of x less e: 2^-k * x.
        tti!(SfpMov { src: $f.e, dest: $f.m, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: 4, dest: $f.m, mode: IADD_SUB | IADD_CC_NONE });
        // s' = the bits of -4 less e: -4 * 2^-k. -4 takes x's LReg.
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: NEG_FOUR_BF16 });
        tti!(SfpMov { src: $f.e, dest: 5, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: 4, dest: 5, mode: IADD_SUB | IADD_CC_NONE });
        // t = -0.25 * s' - 1.
        tti!(SfpLoadI { lreg: $f.neg_quarter, format: ImmFormat::Bf16, imm: NEG_QUARTER_BF16 });
        tti!(SfpMad { a: $f.neg_quarter, b: 5, c: LREG_NEG_ONE, dest: $f.t, mode: MAD_NONE });
        tti!(SfpAbs { imm: 0, src: $f.e, dest: $f.abs_e, mode: SFPABS_INT });
        // m = 1 * m + t.
        tti!(SfpAdd { a: LREG_ONE, b: $f.m, c: $f.t, dest: $f.m, mode: MAD_NONE });
        // r = P(m), and between its steps e_float = |e| as a float and s = m * m.
        if $f.fp32 {
            tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: FP32_P10_FP16 });
            horner_fp16!(0, $f.m, $f.t, FP32_P9_FP16);
            horner_fp16!(0, $f.m, $f.t, FP32_P8_FP16);
            horner_fp16!(0, $f.m, $f.t, FP32_P7_FP16);
            horner_fp16!(0, $f.m, $f.t, FP32_P6_FP16);
            horner_fp16!(0, $f.m, $f.t, FP32_P5_FP16);
            tti!(SfpCast { src: $f.abs_e, dest: $f.abs_e, mode: SFPCAST_SM32_TO_FP32_RNE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: $f.m, b: $f.m, c: LREG_ZERO, dest: $f.t, mode: MAD_NONE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
            tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: NEG_HALF_BF16 });
            tti!(SfpMad { a: 0, b: $f.m, c: 6, dest: 0, mode: MAD_NONE });
        } else {
            tti!(SfpCast { src: $f.abs_e, dest: $f.abs_e, mode: SFPCAST_SM32_TO_FP32_RNE });
            tti!(SfpMad { a: $f.neg_quarter, b: $f.m, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
            tti!(SfpMul { a: $f.m, b: $f.m, c: LREG_ZERO, dest: $f.t, mode: MAD_NONE });
            tti!(SfpMad { a: 0, b: $f.m, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
        }
        // e_float takes e's sign, in e's LReg.
        tti!(SfpSetSgn { imm: 0, src: $f.abs_e, dest: $f.e, mode: SETSGN_FROM_DEST });
        // r = r * s + m.
        tti!(SfpMad { a: 0, b: $f.t, c: $f.m, dest: 0, mode: MAD_NONE });
        // +infinity takes m's LReg.
        tti!(SfpLoadI { lreg: $f.m, format: ImmFormat::Bf16, imm: INFINITY_BF16 });
        // r = e_float * ln(2) * 2^-23 + r.
        tti!(SfpMad { a: $f.e, b: LREG_PRGM0, c: 0, dest: 0, mode: MAD_NONE });
        // Where the bits of u are not below +infinity's (u is +infinity or NaN), r = u. The flags the subtract sets
        // narrow the lanes of the v_if above; no flag stack is used.
        tti!(SfpIAdd { imm: 0, src: $f.u, dest: $f.m, mode: IADD_SUB | IADD_CC_GTE0 });
        tti!(SfpMov { src: $f.u, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        if !$f.fp32 {
            // To BF16, round to nearest; `b` is not read.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: 0,
                dest: 0,
                mode: STOCH_FP32_TO_BF16
            });
        }
        tti!(dst_store(0, 0));
    };
}

/// `iterations` vectors to `ln(1 + x)` (calculate_log1p; its APPROXIMATION_MODE and FAST_APPROX select nothing).
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            log1p_vector!(FP32_FORM);
        } else {
            log1p_vector!(BF16_FORM);
        }
        tti!(NEXT_VECTOR);
    }
}
