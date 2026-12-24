// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_exp.h, which carries this notice:
//
// The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2021, Norbert Juffa
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! The exponential of a float tile, `e^x`, or `e^(s x)` with a scale `s` (ckernel_sfpu_exp.h). `calculate` has the
//! C++ kernel's four forms, and `init` sets up the one that will run:
//!
//! - accurate, for a 16-bit Dst (`exp_21f_bf16`): the `exp_21f` algorithm of Moroz and others, rounded to BF16;
//! - accurate, for a 32-bit Dst (`exp_fp32_accurate`): a two-part reduction by ln 2 and a polynomial, after N. Juffa,
//!   with overflow to infinity and underflow to zero;
//! - approximate, negative inputs clamped: Schraudolph's approximation as two load macros (SFPLOADMACRO), one that
//!   raises the input to a threshold, -88.5 over the scale, and one that computes. A call covers the 8 vectors of
//!   one face;
//! - approximate, not clamped: the same approximation as one load macro a vector, and an SFPSHFT2 beside each.
//!
//! Of the C++ kernel's two kinds of scale this has the BF16 one, an SFPMULI on the input. The FP32 one
//! (`SCALE_FP32`) is not here.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::kernels::math_eltwise_unary_sfpu;

/// 1/ln 2: EXP_21F_ONE_LN2 of the 16-bit form and EXP_FP32_LOG2E of the 32-bit form.
const ONE_LN2: u32 = 0x3fb8_aa3b; // 1.4426950

/// exp_21f: the bias of xlog2 and its upper bound, as BF16, and the coefficients of the polynomial for `2^fraction`
/// (EXP_21F_C0 to C2). The C++ kernel loads c0 as the FP16 nearest to it.
const EXP_21F_BIAS_BF16: u32 = 0x42fe; // 127.0
const EXP_21F_XLOG2_MAX_BF16: u32 = 0x437f; // 255.0
const EXP_21F_C0_FP16: u32 = 0x3c02; // 1.0019531, for 1.0017248
const EXP_21F_C1: u32 = 0x33a8_5ada; // 7.839635e-8
const EXP_21F_C2: u32 = 0x27ac_a418; // 4.791750e-15

/// The 32-bit form: -ln 2 in two parts (EXP_FP32_NEG_LN2_HI, EXP_FP32_NEG_LN2_LO), and the polynomial's coefficients
/// from the highest down to the one before the two ones (EXP_FP32_P0, exact as FP16, EXP_FP32_P1, EXP_FP32_C2 to C4).
const EXP_FP32_NEG_LN2_HI: u32 = 0xbf31_7200; // -6.93145752e-1
const EXP_FP32_NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6
const EXP_FP32_P0_FP16: u32 = 0x15a5; // 1.37805939e-3
const EXP_FP32_P1: u32 = 0x3c09_2f6e; // 8.37312452e-3
const EXP_FP32_C2: u32 = 0x3d2a_adad; // 4.16695364e-2
const EXP_FP32_C3: u32 = 0x3e2a_aa28; // 1.66664720e-1
const EXP_FP32_C4: u32 = 0x3eff_fffb; // 4.99999851e-1

/// +infinity as SFPMULI's BF16 immediate (EXP_FP32_INF_FP16B).
const INF_BF16: u32 = 0x7f80;

/// -255 and -1 as SFPIADD's 12-bit immediate.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;

/// Schraudolph's approximation reads `A x + (B - C)`, rounded to an integer and shifted left by 15 bits, as a float:
/// A is 2^8 / ln 2, B is 127 * 2^8, and C, about 11.2, spreads the error. Below THRESHOLD the result would
/// underflow.
const LN2_RECIP: f32 = 1.442_695_040_888_963_4;
const A: f32 = 256.0 * LN2_RECIP; // 369.329925537109375, 0x43b8aa3b
const B_MINUS_C: u32 = 0x46fd_e9a3; // 32500.818359375
const THRESHOLD: f32 = -88.5; // 0xc2b10000

/// The bits the rounded integer is shifted left by.
const TO_EXPONENT: u32 = 15;

/// A and THRESHOLD for `e^(s x)`, with `s` the FP32 of bit pattern `SCALE` (exp_init's A_scaled and
/// THRESHOLD_scaled). The C++ init takes the scale as a template argument and its compiler folds the two; these are
/// folded when the Rust is built.
struct Scaled<const SCALE: u32>;

impl<const SCALE: u32> Scaled<SCALE> {
    const A: u32 = (A * f32::from_bits(SCALE)).to_bits();
    const THRESHOLD: u32 = (THRESHOLD / f32::from_bits(SCALE)).to_bits();
}

/// The load macros of the approximate form with the clamp, by their sequence: 1 raises the vector to the threshold
/// and stores it back, 0 computes the result from it.
const COMPUTE: u32 = 0;
const SANITIZE: u32 = 1;

/// Sequence 1, behind the load into LReg `a`: template 0 in the next cycle, which leaves the larger of `a` and the
/// threshold in `a`, and `a` stored two cycles after that, when the SFPSWAP is done.
const SANITIZE_SEQUENCE: u32 = macro_sequence(
    macro_step(MACRO_RUN_TEMPLATE0, 0, 0),
    MACRO_RUN_NOTHING,
    MACRO_RUN_NOTHING,
    macro_step(MACRO_RUN_STORE, 2, 0),
);

/// Sequence 0, behind the load into LReg `a`: `a = A * a + (B - C)` (template 1) in the next cycle, then two, three
/// and four cycles after that `a` rounded to an unsigned 16-bit integer (template 2), LReg 16 = `a << 15` (template
/// 3), and LReg 16 stored.
const COMPUTE_SEQUENCE: u32 = macro_sequence(
    macro_step(MACRO_RUN_TEMPLATE0 + 3, 3, MACRO_LREG16 | MACRO_LREG_AS_VB),
    macro_step(MACRO_RUN_TEMPLATE0 + 1, 0, MACRO_LREG_AS_VB),
    macro_step(MACRO_RUN_TEMPLATE0 + 2, 2, 0),
    macro_step(MACRO_RUN_STORE, 4, MACRO_LREG16),
);

/// The one sequence of the approximate form without the clamp, behind the load into LReg `a`:
/// `a = A * a + (B - C)` (template 1), `a` rounded to a sign-magnitude 16-bit integer (template 2), LReg 16 = LReg
/// 4 with `a`'s sign (template 3), LReg 16 stored. In between, an SFPSHFT2 the kernel issues itself puts `a << 15`
/// in LReg 4. The delays count instructions.
const UNCLAMPED_SEQUENCE: u32 = macro_sequence(
    macro_step(MACRO_RUN_TEMPLATE0 + 3, 5, MACRO_LREG16 | MACRO_LREG_AS_VB),
    macro_step(MACRO_RUN_TEMPLATE0 + 1, 0, MACRO_LREG_AS_VB),
    macro_step(MACRO_RUN_TEMPLATE0 + 2, 3, 0),
    macro_step(MACRO_RUN_STORE, 6, MACRO_LREG16),
);

/// LReg `$lreg` takes the 32 bits `$bits`: the low half, then the high half, each leaving the other
/// (_sfpu_exp_fp32_load_imm32_; _sfpu_load_imm32_ of ckernel_sfpu_load_config.h).
macro_rules! load_imm32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::Low16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// SFPCONFIG destination `$dest` (a programmable constant, or a part of the load macros' configuration) takes the
/// 32 bits `$bits`, through LReg 0 (_sfpu_load_config32_ of ckernel_sfpu_load_config.h).
macro_rules! load_config32 {
    ($dest:expr, $bits:expr) => {
        load_imm32!(0, $bits);
        tti!(SfpConfig { imm: 0, dest: $dest, mode: CONFIG_FROM_LREG0 });
    };
}

/// The vector `index` past the row counter into LReg `lreg` (0 to 3), with load macro `sequence` scheduled behind
/// the load; the row counter stays.
const fn load_macro(sequence: u32, lreg: u32, index: u32) -> SfpLoadMacro {
    SfpLoadMacro {
        lreg: sequence << 2 | lreg,
        format: SfpFormat::SrcB as u32,
        addr_mod: ADDR_MOD_HOLD,
        dst_addr: 2 * index,
    }
}

/// The vector at the row counter into LReg `lreg` (0 to 3), with load macro 0 scheduled behind the load; the row
/// counter steps to the next vector.
const fn load_macro_next(lreg: u32) -> SfpLoadMacro {
    SfpLoadMacro { lreg, format: SfpFormat::SrcB as u32, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 }
}

/// LReg 4 = LReg `lreg` shifted left by the 15 in `LREG_PRGM2`: the rounded integer of the vector loaded into
/// `lreg` two load macros back, moved to where a float has its exponent.
const fn shift_to_exponent(lreg: u32) -> SfpShft2 {
    SfpShft2 { imm: lreg, src: LREG_PRGM2, dest: 4, mode: Shft2Mode::ShiftLReg }
}

/// The SFPU control register and the row counters as the frame's `init` leaves them, and what the form of
/// `calculate` that these arguments pick needs (exp_init): programmable constants, and for an approximate form its
/// load macros. `SCALE` is the scale as an FP32 bit pattern (1.0 for none); only the approximate forms take it
/// here, folded into their constants. The accurate forms take theirs in `calculate`.
pub fn init<const SCALE: u32>(approximation_mode: bool, clamp_negative: bool, is_fp32_dest_acc_en: bool) {
    math_eltwise_unary_sfpu::init();
    if approximation_mode && clamp_negative {
        load_config32!(LREG_PRGM2, Scaled::<SCALE>::THRESHOLD);
        load_config32!(LREG_PRGM0, Scaled::<SCALE>::A);
        load_config32!(LREG_PRGM1, B_MINUS_C);

        // Template 0, the larger of the loaded vector and the threshold: an SFPSWAP with a constant LReg as its
        // destination. Written as a word through SFPCONFIG, since an instruction with LReg 14 as its destination
        // would become template 2 itself.
        const RAISE_TO_THRESHOLD: u32 = SfpSwap { a: 0, b: LREG_PRGM2, mode: SWAP_MIN_MAX }.word();
        load_config32!(SFPCONFIG_DEST_MACRO_INST0, RAISE_TO_THRESHOLD);
        tti!(SfpNop);
        // Templates 1 to 3, each from an instruction that has the template as its destination: A * x + (B - C), the
        // rounding to an unsigned 16-bit integer, the shift.
        tti!(SfpMad { a: LREG_PRGM0, b: 0, c: LREG_PRGM1, dest: MACRO_TEMPLATE0 + 1, mode: MAD_NONE });
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: 0,
            src: 0,
            dest: MACRO_TEMPLATE0 + 2,
            mode: STOCH_FP32_TO_UINT16 | STOCH_IMM8
        });
        tti!(SfpShft { imm: TO_EXPONENT, src: 0, dest: MACRO_TEMPLATE0 + 3, mode: SFPSHFT_ARG_IMM });

        load_config32!(SFPCONFIG_DEST_MACRO_SEQ0 + SANITIZE, SANITIZE_SEQUENCE);
        load_config32!(SFPCONFIG_DEST_MACRO_SEQ0 + COMPUTE, COMPUTE_SEQUENCE);
        // The sequences store in the thread's Dst format, and their delays count cycles.
        tti!(SfpConfig {
            imm: macro_ctrl(SfpFormat::SrcB as u32, 0, 0),
            dest: SFPCONFIG_DEST_MACRO_CTRL,
            mode: CONFIG_IMM
        });
    } else if approximation_mode {
        load_config32!(LREG_PRGM0, Scaled::<SCALE>::A);
        load_config32!(LREG_PRGM1, B_MINUS_C);
        // The shift amount, where SFPSHFT2 reads it.
        load_config32!(LREG_PRGM2, TO_EXPONENT);

        // Templates 1 to 3: A * x + (B - C), the rounding to a sign-magnitude 16-bit integer, and LReg 4 with the
        // sign of that integer.
        tti!(SfpMad { a: LREG_PRGM0, b: 0, c: LREG_PRGM1, dest: MACRO_TEMPLATE0 + 1, mode: MAD_NONE });
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: 0,
            src: 0,
            dest: MACRO_TEMPLATE0 + 2,
            mode: STOCH_FP32_TO_SMAG16
        });
        tti!(SfpSetSgn { imm: 0, src: 4, dest: MACRO_TEMPLATE0 + 3, mode: SETSGN_FROM_DEST });

        load_config32!(SFPCONFIG_DEST_MACRO_SEQ0, UNCLAMPED_SEQUENCE);
        // The sequence stores in the thread's Dst format, and every sub-unit's delay counts instructions: a pause in
        // the instructions cannot part a vector's SFPSHFT2 from its sequence.
        tti!(SfpConfig {
            imm: macro_ctrl(SfpFormat::SrcB as u32, 0, 0xf),
            dest: SFPCONFIG_DEST_MACRO_CTRL,
            mode: CONFIG_IMM
        });
        // Here the C++ init records the instructions of `calculate` in the replay buffer, without running them.
        tti!(SfpNop);
    } else if !is_fp32_dest_acc_en {
        // exp_21f's 1/ln 2 and c2; the C++ init loads the high half first here.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: ONE_LN2 >> 16 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: ONE_LN2 & 0xffff });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM0, mode: CONFIG_FROM_LREG0 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: EXP_21F_C2 >> 16 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: EXP_21F_C2 & 0xffff });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM1, mode: CONFIG_FROM_LREG0 });
    } else {
        load_config32!(LREG_PRGM0, ONE_LN2);
        load_config32!(LREG_PRGM1, EXP_FP32_NEG_LN2_HI);
        load_config32!(LREG_PRGM2, EXP_FP32_NEG_LN2_LO);
    }
}

/// `iterations` vectors to `e^x` by exp_21f, each first multiplied by `scale`, BF16 bits, if there is one
/// (_sfpu_exp_21f_bf16_tti_). With a 16-bit Dst the result is rounded to BF16, to nearest, before the store
/// truncates it. Needs `init` for the accurate form with a 16-bit Dst: 1/ln 2 in `LREG_PRGM0` and c2 in
/// `LREG_PRGM1`.
///
/// `e^x = 2^(x / ln 2)`. With 127 added, `x / ln 2` as a fixed-point number is the bits of a float whose exponent
/// is the integer part: that float's mantissa, the fraction, is replaced by a polynomial's value for `2^fraction`.
///
/// The C++ kernel records a vector's instructions in the replay buffer and replays them for the other vectors.
pub fn exp_21f_bf16(iterations: u32, is_fp32_dest_acc_en: bool, scale: Option<u32>) {
    // What every vector reads: 127 in LReg 5, c1 in LReg 6 and c0 in LReg 7.
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: EXP_21F_BIAS_BF16 });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::High16, imm: EXP_21F_C1 >> 16 });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Low16, imm: EXP_21F_C1 & 0xffff });
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::Fp16, imm: EXP_21F_C0_FP16 });
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        if let Some(scale) = scale {
            push(SfpMulI { imm: scale & 0xffff, dest: 0, mode: MAD_NONE });
        }
        // LReg 3 = xlog2 = x / ln 2 + 127.
        tti!(SfpMad { a: 0, b: LREG_PRGM0, c: 5, dest: 3, mode: MAD_NONE });
        // The upper bound, loaded while SFPMAD's result is on its way.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: EXP_21F_XLOG2_MAX_BF16 });
        // xlog2 no more than 255 (SFPSWAP: `b` takes the minimum).
        tti!(SfpSwap { a: 1, b: 3, mode: SWAP_MIN_MAX });
        // LReg 0 = xlog2 with 23 bits of fraction, as an integer: its mantissa under the hidden bit, shifted left by
        // its exponent (_float_to_int32_for_exp_21f_).
        tti!(SfpExExp { imm: 0, src: 3, dest: 1, mode: SFPEXEXP_DEBIAS });
        tti!(SfpExMan { imm: 0, src: 3, dest: 0, mode: SFPEXMAN_PAD8 });
        tti!(SfpShft { imm: 0, src: 1, dest: 0, mode: SFPSHFT_NONE });
        // LReg 1 = the fraction: the mantissa of LReg 0 read as a float, converted to a float.
        tti!(SfpExMan { imm: 0, src: 0, dest: 1, mode: SFPEXMAN_PAD9 });
        tti!(SfpCast { src: 1, dest: 1, mode: SFPCAST_SM32_TO_FP32_RNE });
        // LReg 1 = c0 + fraction * (c1 + fraction * c2), in two SFPMADs.
        tti!(SfpMad { a: 1, b: LREG_PRGM1, c: 6, dest: 2, mode: MAD_NONE });
        // While the first one's result is on its way: LReg 3 = all ones where xlog2 > 0, zero elsewhere.
        tti!(SfpGt { imm: 0, src: LREG_ZERO, dest: 3, mode: SFPCMP_SET_VD });
        tti!(SfpMad { a: 2, b: 1, c: 7, dest: 1, mode: MAD_NONE });
        // While the second one's is: where xlog2 <= 0, LReg 0 becomes zero, and so does the exponent the result
        // takes from it: a denormal, which ends up as zero.
        tti!(SfpAnd { imm: 0, src: 3, dest: 0, mode: SFPAND_USE_VB });
        // LReg 0 = the polynomial's value with LReg 0's exponent: 2^integer * 2^fraction.
        tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_FROM_EXPONENT });
        if !is_fp32_dest_acc_en {
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: 0,
                dest: 0,
                mode: STOCH_FP32_TO_BF16
            });
        }
        // The store steps the row counter to the next vector.
        tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
}

/// `iterations` vectors to `e^x` in FP32, each first multiplied by `scale`, BF16 bits, if there is one
/// (_sfpu_exp_fp32_accurate_tti_). A NaN gives NaN, +infinity itself, and -infinity zero. Needs `init` for the
/// accurate form with a 32-bit Dst: 1/ln 2 in `LREG_PRGM0` and -ln 2 in two parts in `LREG_PRGM1` and `2`.
///
/// With `j` the integer nearest to `a / ln 2` and `f = a - j ln 2`, `e^a = 2^j e^f`, and `e^f` is a polynomial in
/// `f`.
///
/// The C++ kernel records a vector's instructions up to the SFPMULI in the replay buffer and replays them for the
/// other vectors.
pub fn exp_fp32_accurate(iterations: u32, scale: Option<u32>) {
    // What every vector reads: the polynomial's coefficients from the second on, in LReg 4 to 7.
    load_imm32!(4, EXP_FP32_P1);
    load_imm32!(5, EXP_FP32_C2);
    load_imm32!(6, EXP_FP32_C3);
    load_imm32!(7, EXP_FP32_C4);
    for _ in 0..iterations {
        // LReg 1 = a.
        tti!(dst_load(1, 0));
        if let Some(scale) = scale {
            push(SfpMulI { imm: scale & 0xffff, dest: 1, mode: MAD_NONE });
        }
        // LReg 3 = a / ln 2, and while it is on its way LReg 0 = the polynomial's first coefficient.
        tti!(SfpMul { a: 1, b: LREG_PRGM0, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: EXP_FP32_P0_FP16 });
        // LReg 3 = j, as a sign-magnitude integer of 16 bits; LReg 2 = j as a float.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: 3,
            dest: 3,
            mode: STOCH_FP32_TO_SMAG16
        });
        tti!(SfpCast { src: 3, dest: 2, mode: SFPCAST_SM32_TO_FP32_RNE });
        // LReg 1 = f = a - j ln 2, ln 2 in two parts.
        tti!(SfpMad { a: 2, b: LREG_PRGM1, c: 1, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: LREG_PRGM2, c: 1, dest: 1, mode: MAD_NONE });
        // LReg 0 = r = (((p0 f + p1) f + c2) f + c3) f + c4.
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: 5, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: 6, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: 7, dest: 0, mode: MAD_NONE });
        // While the last one's result is on its way: LReg 3 = j in two's complement. The conversion from two's
        // complement to sign-magnitude is its own inverse.
        tti!(SfpCast { src: 3, dest: 3, mode: SFPCAST_INT32_SM32 });
        // LReg 0 = y = r f + 1 and LReg 1 = r = y f + 1.
        tti!(SfpMad { a: 0, b: 1, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: LREG_ONE, dest: 1, mode: MAD_NONE });
        // y = infinity, or NaN from a NaN: the result where the exponent below overflows.
        tti!(SfpMulI { imm: INF_BF16, dest: 0, mode: MAD_NONE });
        // LReg 2 = e = r's exponent as the float holds it, plus j.
        tti!(SfpExExp { imm: 0, src: 1, dest: 2, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpIAdd { imm: 0, src: 3, dest: 2, mode: IADD_CC_NONE });
        // In the lanes with e < 255 (the sign of e - 255, in LReg 3, sets the flags): y = r with e as its exponent.
        tti!(SfpIAdd { imm: MINUS_255, src: 2, dest: 3, mode: IADD_IMM });
        tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
        tti!(SfpSetExp { imm: 0, src: 1, dest: 0, mode: SETEXP_NONE });
        // Of those, in the lanes with e < 1: y = 0, the underflow.
        tti!(SfpIAdd { imm: MINUS_1, src: 2, dest: 2, mode: IADD_IMM });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        // The store steps the row counter to the next vector.
        tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
}

/// `iterations` vectors to `e^x`, or to `e^(s x)` (calculate_exponential), in the form the arguments pick; `init`
/// must have had the same ones. `scale`, if there is one, is `s` as BF16 bits (the C++ kernel's `SCALE_EN` and
/// `exp_base_scale_factor`): the accurate forms multiply the input by it, and the approximate forms do not read it,
/// as `init` has put the scale in their constants.
///
/// The approximate form with `clamp_negative` does not read `iterations` either: it covers 8 vectors, a face. The
/// approximate form without it takes 8 or 32, and is right for inputs from -88 to 0.72: above, the result stays at
/// `e^0.72`, and below it is negative, for a ReLU after it to clear.
pub fn calculate(
    iterations: u32,
    approximation_mode: bool,
    is_fp32_dest_acc_en: bool,
    clamp_negative: bool,
    scale: Option<u32>,
) {
    if !approximation_mode {
        if !is_fp32_dest_acc_en {
            exp_21f_bf16(iterations, is_fp32_dest_acc_en, scale);
        } else {
            exp_fp32_accurate(iterations, scale);
        }
    } else if clamp_negative {
        // The 8 vectors raised to the threshold in Dst, through LReg 0 to 3 in turn. SFPSWAP takes two cycles and
        // the next one cannot start in its second: an SFPNOP between the load macros.
        tti!(load_macro(SANITIZE, 0, 0));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 1, 1));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 2, 2));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 3, 3));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 0, 4));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 1, 5));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 2, 6));
        tti!(SfpNop);
        tti!(load_macro(SANITIZE, 3, 7));
        // None here: the sequence that follows does not start on the simple sub-unit, where SFPSWAP runs.
        // The 8 vectors again, computed: a vector a cycle.
        tti!(load_macro(COMPUTE, 0, 0));
        tti!(load_macro(COMPUTE, 1, 1));
        tti!(load_macro(COMPUTE, 2, 2));
        tti!(load_macro(COMPUTE, 3, 3));
        tti!(load_macro(COMPUTE, 0, 4));
        tti!(load_macro(COMPUTE, 1, 5));
        tti!(load_macro(COMPUTE, 2, 6));
        tti!(load_macro(COMPUTE, 3, 7));
        // Time for the last sequence before the next call's first load macro.
        tti!(SfpNop);
    } else {
        llk_assert!(iterations == 8 || iterations == 32);
        // A load macro a vector, through LReg 0 to 3 in turn, and after each the SFPSHFT2 of the vector two back,
        // whose rounding is done by then. The very first two shift nothing that is used: they are there to count
        // as instructions. The C++ kernel replays these from the record its init made.
        for _ in 0..iterations / 4 {
            tti!(load_macro_next(0));
            tti!(shift_to_exponent(2));
            tti!(load_macro_next(1));
            tti!(shift_to_exponent(3));
            tti!(load_macro_next(2));
            tti!(shift_to_exponent(0));
            tti!(load_macro_next(3));
            tti!(shift_to_exponent(1));
        }
        // The last two vectors' SFPSHFT2, with an SFPNOP where the loop has a load macro, and two more instructions
        // for the last sequence to count.
        tti!(SfpNop);
        tti!(shift_to_exponent(2));
        tti!(SfpNop);
        tti!(shift_to_exponent(3));
        tti!(SfpNop);
        tti!(SfpNop);
    }
}
