// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Code in this file is ported from ckernel_sfpu_expm1.h, which carries this notice:
//
// The expm1(x) code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2023 Norbert Juffa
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

//! e to the power of a float tile, less one (ckernel_sfpu_expm1.h).
//!
//! With i the integer nearest to a / ln 2 and f = a - i * ln 2, expm1(a) = 2^i * (expm1(f) + 1) - 1. The kernels
//! take r = expm1(f) from a polynomial and rebuild at half scale, with t = 0.5 * 2^i: expm1(a) = 2 * (r * t + t - 0.5),
//! which neither underflows for tiny values nor overflows for huge ones.
use super::*;
use crate::llk::kernels::math_common;

// BF16 immediates of SFPADDI, SFPMULI and the one-instruction SFPLOADI.
const BF16_ROUNDING_BIAS: u32 = 0x4b40; // 12582912.0, 1.5 * 2^23: a float this large has no fraction bits
const BF16_NEG_ROUNDING_BIAS: u32 = 0xcb40; // -12582912.0
const BF16_HALF: u32 = 0x3f00; // 0.5
const BF16_NEG_HALF: u32 = 0xbf00; // -0.5
const BF16_TWO: u32 = 0x4000; // 2.0
const BF16_NEG_TWO: u32 = 0xc000; // -2.0
const BF16_INFINITY: u32 = 0x7f80; // +inf

/// log2(e), the operation's first programmable constant.
const LOG2E: u32 = 0x3fb8_aa3b; // 1.442695

// The 32-bit form: -ln 2 in two parts, and the polynomial's c1 to c5 (c0 is the float next below 0.5). The high
// part of -ln 2 and c1 are the other two programmable constants.
const FP32_NEG_LN2_HI: u32 = 0xbf31_7200; // -0.693145752
const FP32_NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6
const FP32_C1: u32 = 0x3e2a_aaae; // 1.666667163e-1
const FP32_C2: u32 = 0x3d2a_aacf; // 4.166680202e-2
const FP32_C3: u32 = 0x3c08_88fb; // 8.333439939e-3
const FP32_C4: u32 = 0x3ab6_98f2; // 1.393107930e-3
const FP32_C5_BF16: u32 = 0x394f; // 1.974105835e-04, exact as BF16

// The 16-bit form: -ln 2 and the polynomial's c1 to c3 (c0 is 0.5), each of the three in the one-instruction form
// it is exact in. -ln 2 and c1 are the other two programmable constants.
const BF16_NEG_LN2: u32 = 0xbf31_7218; // -0.6931471805599453
const BF16_C1_FP16: u32 = 0x3155; // 1.666259766e-01, as FP16
const BF16_C2_FP16: u32 = 0x2959; // 4.177856445e-02, as FP16
const BF16_C3_BF16: u32 = 0x3c09; // 8.361816406e-03, as BF16

// SFPIADD's 12-bit immediates.
const MINUS_1: u32 = (-1i32 as u32) & 0xfff;
const MINUS_127: u32 = (-127i32 as u32) & 0xfff;

/// sfpi's `vInt << unsigned`: `dest` takes `src` shifted by the immediate. The compiler sets the arithmetic mode for
/// a shift to the left as well.
const SHIFT_BY_IMM: u32 = SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC;

/// The row counters to zero, and log2(e), -ln 2 (for a 32-bit Dst its high part) and the polynomial's c1 in the
/// programmable constants (expm1_init). Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, LOG2E);
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM1, FP32_NEG_LN2_HI);
        set_prgm_float(LREG_PRGM2, FP32_C1);
    } else {
        set_prgm_float(LREG_PRGM1, BF16_NEG_LN2);
        // This c1 is exact as FP16: one SFPLOADI.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: BF16_C1_FP16 });
        tti!(SfpConfig { imm: 0, dest: LREG_PRGM2, mode: CONFIG_FROM_LREG0 });
    }
}

/// `iterations` vectors to e to their power, less one (calculate_expm1). With a 16-bit Dst the result is rounded to
/// the nearest BF16 for the store, which truncates.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    for _ in 0..iterations {
        if is_fp32_dest_acc_en {
            tti!(dst_load(0, 0));
            expm1_fp32();
        } else {
            tti!(dst_load(3, 0));
            expm1_bf16();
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
        tti!(NEXT_VECTOR);
    }
}

/// LReg 0, a, to expm1(a) in LReg 0, for a 32-bit Dst (_sfpu_expm1_ with `is_fp32_dest_acc_en`). Every other general
/// LReg is used on the way.
#[inline(always)]
fn expm1_fp32() {
    // j = log2e * a + rounding_bias: the sum's bits are 1.5 * 2^23 plus i, which stays in LReg 2 for the shift below.
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: BF16_ROUNDING_BIAS });
    tti!(SfpMad { a: LREG_PRGM0, b: 0, c: 2, dest: 2, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: FP32_C5_BF16 });
    // j = j - rounding_bias, i as a float, in a copy.
    tti!(SfpMov { src: 2, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_ROUNDING_BIAS, dest: 4, mode: MAD_NONE });
    load_bits!(5, FP32_C4);
    // f = j * -ln(2)_hi + a, then f = j * -ln(2)_lo + f: the low part, and then f, take a's LReg.
    tti!(SfpMad { a: 4, b: LREG_PRGM1, c: 0, dest: 3, mode: MAD_NONE });
    load_bits!(0, FP32_NEG_LN2_LO);
    tti!(SfpMad { a: 4, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    // s = f * f.
    tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
    // Horner's steps on f, in LReg 1.
    tti!(SfpMad { a: 1, b: 0, c: 5, dest: 1, mode: MAD_NONE });
    load_bits!(3, FP32_C3);
    tti!(SfpMad { a: 1, b: 0, c: 3, dest: 1, mode: MAD_NONE });
    load_bits!(3, FP32_C2);
    tti!(SfpMad { a: 1, b: 0, c: 3, dest: 1, mode: MAD_NONE });
    // w = 0.5.
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: BF16_HALF });
    tti!(SfpMad { a: 1, b: 0, c: LREG_PRGM2, dest: 1, mode: MAD_NONE });
    // c0, the float next below w: w's bits less one.
    tti!(SfpIAdd { imm: MINUS_1, src: 5, dest: 7, mode: IADD_IMM | IADD_CC_NONE });
    // jm1 = j + -1.0, the addend read from the constant LReg in place.
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: LREG_NEG_ONE, dest: 3, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 0, c: 7, dest: 1, mode: MAD_NONE });
    // v_if(jm1 == 0.0f) { u += 0.5f; }: u is f in its own LReg, which nothing reads as f again.
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpAddI { imm: BF16_HALF, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
    // r = r * s + u: expm1(f), and the result where j is zero.
    tti!(SfpMad { a: 1, b: 6, c: 0, dest: 0, mode: MAD_NONE });
    // v_if(j != 0.0f) { v_if(jm1 != 0.0f) {
    tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_NE0 });
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
    // t = 0.5 * 2^i: i shifted to the exponent field, plus w's bits.
    tti!(SfpShft { imm: 23, src: 2, dest: 2, mode: SHIFT_BY_IMM });
    tti!(SfpIAdd { imm: 0, src: 5, dest: 2, mode: IADD_CC_NONE });
    // y = t - w, in a copy of t that takes j's LReg, with w as an immediate.
    tti!(SfpMov { src: 2, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_HALF, dest: 4, mode: MAD_NONE });
    // x = t - y, over w.
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 2, dest: 5, mode: MAD_NEGATE_A });
    // jm2 = jm1 + -1.0, over jm1.
    tti!(SfpAdd { a: LREG_ONE, b: 3, c: LREG_NEG_ONE, dest: 3, mode: MAD_NONE });
    // x = x - w.
    tti!(SfpAddI { imm: BF16_NEG_HALF, dest: 5, mode: MAD_NONE });
    // abs_jm2: negative only for a NaN with its sign bit set.
    tti!(SfpAbs { imm: 0, src: 3, dest: 1, mode: SFPABS_FLOAT });
    // r = r * t + x.
    tti!(SfpMad { a: 0, b: 2, c: 5, dest: 0, mode: MAD_NONE });
    // clamped, abs_jm2 as an 8-bit sign-magnitude integer: at most 127.
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 1, dest: 1, mode: STOCH_FP32_TO_SMAG8 });
    // r += y.
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: 4, dest: 0, mode: MAD_NONE });
    // v_if(clamped >= 127): the lanes where clamped - 127 is not negative.
    tti!(SfpIAdd { imm: MINUS_127, src: 1, dest: 1, mode: IADD_IMM | IADD_CC_GTE0 });
    // r = jm2 * infinity: +inf on the positive side, and a NaN stays one.
    tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
    tti!(SfpMulI { imm: BF16_INFINITY, dest: 0, mode: MAD_NONE });
    // v_if(jm2 < 0.0f) { r = -0.5f; }, as 0.0 > jm2: the negative side, -1 once doubled.
    tti!(SfpGt { imm: 0, src: 3, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_NEG_HALF });
    // The three inner v_endif: back to the lanes where j is not zero.
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
    // r *= 2.0f.
    tti!(SfpMulI { imm: BF16_TWO, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
}

/// LReg 3, a, to expm1(a) in LReg 0, for a 16-bit Dst (_sfpu_expm1_ without `is_fp32_dest_acc_en`). LReg 1 to 5 are
/// used on the way.
#[inline(always)]
fn expm1_bf16() {
    // j = log2e * a + rounding_bias: the sum's bits are 1.5 * 2^23 plus i, which stays in LReg 4 for the shift below.
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: BF16_ROUNDING_BIAS });
    tti!(SfpMad { a: LREG_PRGM0, b: 3, c: 1, dest: 4, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_C3_BF16 });
    // j = j - rounding_bias, i as a float, in a copy.
    tti!(SfpMov { src: 4, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_ROUNDING_BIAS, dest: 2, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: BF16_C2_FP16 });
    // f = j * -ln(2) + a.
    tti!(SfpMad { a: 2, b: LREG_PRGM1, c: 3, dest: 1, mode: MAD_NONE });
    // Horner's steps on f, in LReg 0, down to c0 = w; s = f * f between them, over c2.
    tti!(SfpMad { a: 0, b: 1, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 1, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    // w = 0.5, over a.
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: BF16_HALF });
    tti!(SfpMad { a: 0, b: 1, c: 3, dest: 0, mode: MAD_NONE });
    // r = r * s + f: expm1(f), and the result where j is zero.
    tti!(SfpMad { a: 0, b: 5, c: 1, dest: 0, mode: MAD_NONE });
    // v_if(j != 0.0f) {
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_NE0 });
    // jm2 = j + -2.0f, over j in the lanes the test leaves.
    tti!(SfpAddI { imm: BF16_NEG_TWO, dest: 2, mode: MAD_NONE });
    // scale = 0.5 * 2^i: i shifted to the exponent field, plus w's bits.
    tti!(SfpShft { imm: 23, src: 4, dest: 1, mode: SHIFT_BY_IMM });
    tti!(SfpIAdd { imm: 0, src: 3, dest: 1, mode: IADD_CC_NONE });
    // abs_jm2, over w: negative only for a NaN with its sign bit set.
    tti!(SfpAbs { imm: 0, src: 2, dest: 3, mode: SFPABS_FLOAT });
    // bias = scale - w, in a copy of scale, with w as an immediate.
    tti!(SfpMov { src: 1, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_HALF, dest: 4, mode: MAD_NONE });
    // tail, abs_jm2 as an 8-bit sign-magnitude integer: at most 127.
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 3, dest: 3, mode: STOCH_FP32_TO_SMAG8 });
    // r = scale * r + bias.
    tti!(SfpMad { a: 1, b: 0, c: 4, dest: 0, mode: MAD_NONE });
    // v_if(tail >= 127): the lanes where tail - 127 is not negative. The compiler leaves the push of the outer
    // test's lanes until here.
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
    tti!(SfpIAdd { imm: MINUS_127, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_GTE0 });
    // r = jm2 * infinity: +inf on the positive side, and a NaN stays one.
    tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
    tti!(SfpMulI { imm: BF16_INFINITY, dest: 0, mode: MAD_NONE });
    // v_if(jm2 < 0.0f) { r = -0.5f; }, as 0.0 > jm2: the negative side, -1 once doubled.
    tti!(SfpGt { imm: 0, src: 2, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_NEG_HALF });
    // The two inner v_endif: back to the lanes where j is not zero.
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
    // r *= 2.0f.
    tti!(SfpMulI { imm: BF16_TWO, dest: 0, mode: MAD_NONE });
    tti!(ALL_LANES);
}
