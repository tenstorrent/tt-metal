// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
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

//! Tanhshrink, `x - tanh(x)`, of a float tile (ckernel_sfpu_tanhshrink.h, and the whole-tile BF16 form of
//! ckernel_sfpu_tanhshrink_bf16.h). Up to `|x|` of 1 the difference cancels, so there the result is `x^3 Q(x^2)`,
//! with Q fitted to `(x - tanh(x)) / x^3`; beyond, it is the difference itself.
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

// For a 32-bit Dst: Q(u) = Q0 + u (Q1 + .. + u Q6), and the bound on |x| past which tanh(|x|) is 1.
const Q0: u32 = 0x3eaa_aaaa; // 3.3333331347e-01
const Q1: u32 = 0xbe08_87ff; // -1.3333128393e-01
const Q2: u32 = 0x3d5c_eac5; // 5.3934831172e-02
const Q3: u32 = 0xbcb1_70eb; // -2.1660288796e-02
const Q4: u32 = 0x3c06_aa0c; // 8.2192532718e-03
const Q5: u32 = 0xbb24_8b70; // -2.5107525289e-03
const Q6: u32 = 0x39dc_9dd7; // 4.2079269770e-04
const SATURATION_BF16: u32 = 0x4110; // 9.0
const TWO: u32 = 0x4000_0000; // 2.0
const NEG_TWO_BF16: u32 = 0xc000; // -2.0
const NEG_ZERO_BF16: u32 = 0x8000; // -0.0

// The exponential's constants (ckernel_sfpu_exp.h): log2(e), -ln 2 in two parts, and the polynomial for
// exp(f) = 1 + f + f^2 (P4 + f (P3 + f (P2 + f (P1 + f P0)))).
const EXP_FP32_LOG2E: u32 = 0x3fb8_aa3b; // 1.4426950216293334961
const EXP_FP32_NEG_LN2_HI: u32 = 0xbf31_7200; // -6.93145752e-1
const EXP_FP32_NEG_LN2_LO: u32 = 0xb5bf_be8e; // -1.42860677e-6
const EXP_FP32_P0_FP16: u32 = 0x15a5; // 1.37805939e-3
const EXP_FP32_P1: u32 = 0x3c09_2f6e; // 8.37312452e-3
const EXP_FP32_P2: u32 = 0x3d2a_adad; // 4.16695364e-2
const EXP_FP32_P3: u32 = 0x3e2a_aa28; // 1.66664720e-1
const EXP_FP32_P4: u32 = 0x3eff_fffb; // 4.99999851e-1

// For a 16-bit Dst, what tanhshrink_init programs for the C++ kernel's own loop.
const BF16_Q0: u32 = 0x3eaa_a637; // 3.3329936862e-01 (TANHSHRINK_BF16_Q0)
const BF16_Q1: u32 = 0xbe07_67b9; // -1.3223160803e-01 (TANHSHRINK_BF16_Q1)
const BF16_P0: u32 = 0x3d7d_4068; // 6.1829000893e-02 (TANHSHRINK_BF16_P0)

// The whole-tile BF16 form: with m = min(|x|, 3), the larger of m^3 (C3 + m (C4 + .. + m C8)) and |x| - 1.
const TILE_BOUND: u32 = 0x4040_0000; // 3.0
const TILE_C3: u32 = 0x3eaa_738e; // 3.3291286230e-01
const TILE_C4: u32 = 0x3c52_ec0c; // 1.2873660773e-02
const TILE_C5: u32 = 0xbe4a_3e90; // -1.9750428200e-01
const TILE_C6: u32 = 0x3dec_2fee; // 1.1532579362e-01
const TILE_C7: u32 = 0xbce1_764a; // -2.7522224933e-02
const TILE_C8: u32 = 0x3b20_a66a; // 2.4513253011e-03
/// The sign bit and the eight exponent bits of a BF16 as Dst holds it: the sign, seven mantissa bits, the exponent.
const SIGN_AND_EXPONENT: u32 = 0x80ff;

/// The row counters to zero, and the programmable constants (tanhshrink_init): for a 32-bit Dst the 2.0 of the
/// reciprocal's Newton step (sfpu_reciprocal_init of ckernel_sfpu_recip.h) and the exponential's log2(e) and high
/// part of -ln 2; for a 16-bit Dst Q0, Q1 and P0 of the C++ kernel's own loop. Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if is_fp32_dest_acc_en {
        set_prgm_float(LREG_PRGM0, TWO);
        set_prgm_float(LREG_PRGM1, EXP_FP32_LOG2E);
        set_prgm_float(LREG_PRGM2, EXP_FP32_NEG_LN2_HI);
    } else {
        set_prgm_float(LREG_PRGM0, BF16_Q0);
        set_prgm_float(LREG_PRGM1, BF16_Q1);
        set_prgm_float(LREG_PRGM2, BF16_P0);
    }
}

/// Whether the SFPU reads Dst as BF16 (bf16_dest_tanhshrink): the formats the whole-tile BF16 form below is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// `iterations` vectors to their tanhshrink (calculate_tanhshrink), after `init` for the same Dst.
///
/// A 16-bit Dst is served over a whole tile that the SFPU reads as BF16, by the whole-tile form. The C++ kernel's own
/// loop for a 16-bit Dst (another count, or another format) has no launch in the test and is not here.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        calculate_bf16_tile();
        return;
    }
    llk_assert!(is_fp32_dest_acc_en);
    for _ in 0..iterations {
        // x in LReg 2, |x| in LReg 3, u = x * x in LReg 0.
        tti!(dst_load(2, 0));
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 3, mode: SETSGN_IMM });
        tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // Q(u) in LReg 1 by Horner's rule, the coefficients through LReg 4.
        load_bits!(1, Q6);
        load_bits!(4, Q5);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        load_bits!(4, Q4);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        load_bits!(4, Q3);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        load_bits!(4, Q2);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        load_bits!(4, Q1);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        load_bits!(4, Q0);
        tti!(SfpMad { a: 0, b: 1, c: 4, dest: 1, mode: MAD_NONE });
        // The result for a small |x|, x * u * Q, in LReg 0.
        tti!(SfpMul { a: 2, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });

        // Where |x| > 1: x - tanh(x), with tanh(|x|) = 2 sigmoid(2|x|) - 1.
        tti!(SfpGt { imm: 0, src: LREG_ONE, dest: 3, mode: SFPCMP_SET_CC });
        // axc = min(|x|, 9) in LReg 1. The minimum is taken on a copy in LReg 4, and LReg 1 takes |x| in every lane
        // and the minimum in the lanes of the condition.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: SATURATION_BF16 });
        tti!(SfpMov { src: 3, dest: 4, mode: MOV_ALL_LANES });
        tti!(SfpSwap { a: 1, b: 4, mode: SWAP_MIN_MAX });
        tti!(SfpMov { src: 3, dest: 1, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: 4, dest: 1, mode: MOV_NONE });
        // e = exp(-2 axc): the argument is never positive, so the exponential needs no guard.
        tti!(SfpMulI { imm: NEG_TWO_BF16, dest: 1, mode: MAD_NONE });
        exp_fp32_accurate_unsafe();
        // sig = 1 / (1 + e), in LReg 4.
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_ONE, dest: 1, mode: MAD_NONE });
        reciprocal_iter_2();
        // -tanh(|x|) = 1 - 2 sig: the product and the addend, -1, both negated.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: TWO >> 16 });
        tti!(SfpMad { a: 4, b: 1, c: LREG_NEG_ONE, dest: 4, mode: MAD_NEGATE_A | MAD_NEGATE_C });
        // |x| - tanh(|x|), and into the result under x's sign.
        tti!(SfpAdd { a: LREG_ONE, b: 3, c: 4, dest: 4, mode: MAD_NONE });
        tti!(SfpMov { src: 2, dest: 0, mode: MOV_NONE });
        tti!(SfpSetSgn { imm: 0, src: 4, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(ALL_LANES);

        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// LReg 1, `a`, to `exp(a)` (_sfpu_exp_fp32_accurate_ of ckernel_sfpu_exp.h in its `unsafe` form, which has no guard
/// against overflow and underflow, with log2(e) and the high part of -ln 2 in programmable constants 1 and 2; a copy,
/// to merge with the exponential's kernel): `a = j ln 2 + f` with `j` an integer, the polynomial for `exp(f)`, and
/// `j` added to its exponent. LReg 4 to 7 are used on the way.
#[inline(always)]
fn exp_fp32_accurate_unsafe() {
    // j = a * log2(e) in LReg 6, and the polynomial's first coefficient to LReg 7 meanwhile.
    tti!(SfpMul { a: LREG_PRGM1, b: 1, c: LREG_ZERO, dest: 6, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::Fp16, imm: EXP_FP32_P0_FP16 });
    // j to the nearest integer: sign-magnitude in LReg 6, and as a float in LReg 5.
    tti!(SfpStochRnd {
        rounding: Rounding::Nearest,
        imm: 0,
        b: LREG_ZERO,
        src: 6,
        dest: 6,
        mode: STOCH_FP32_TO_SMAG16
    });
    tti!(SfpCast { src: 6, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
    // f = j * -ln2_hi + a, then f = j * -ln2_lo + f, in LReg 1.
    tti!(SfpMad { a: 5, b: LREG_PRGM2, c: 1, dest: 4, mode: MAD_NONE });
    load_bits!(1, EXP_FP32_NEG_LN2_LO);
    tti!(SfpMad { a: 5, b: 1, c: 4, dest: 1, mode: MAD_NONE });
    // r = exp(f) in LReg 4, by Horner's rule from P0 down to the two ones.
    load_bits!(4, EXP_FP32_P1);
    tti!(SfpMad { a: 7, b: 1, c: 4, dest: 4, mode: MAD_NONE });
    load_bits!(7, EXP_FP32_P2);
    tti!(SfpMad { a: 4, b: 1, c: 7, dest: 4, mode: MAD_NONE });
    load_bits!(7, EXP_FP32_P3);
    tti!(SfpMad { a: 4, b: 1, c: 7, dest: 4, mode: MAD_NONE });
    load_bits!(7, EXP_FP32_P4);
    tti!(SfpMad { a: 4, b: 1, c: 7, dest: 4, mode: MAD_NONE });
    // Between the last steps, j from sign-magnitude to two's complement: its magnitude, then the float j's sign on
    // it, in LReg 5.
    tti!(SfpAbs { imm: 0, src: 6, dest: 6, mode: SFPABS_INT });
    tti!(SfpMad { a: 4, b: 1, c: LREG_ONE, dest: 4, mode: MAD_NONE });
    tti!(SfpSetSgn { imm: 0, src: 6, dest: 5, mode: SETSGN_FROM_DEST });
    tti!(SfpMad { a: 4, b: 1, c: LREG_ONE, dest: 4, mode: MAD_NONE });
    // 2^j * r: r with j added to its exponent.
    tti!(SfpExExp { imm: 0, src: 4, dest: 1, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: 0, src: 5, dest: 1, mode: IADD_CC_NONE });
    tti!(SfpSetExp { imm: 0, src: 4, dest: 1, mode: SETEXP_NONE });
}

/// LReg 1, `x`, to `1 / x` in LReg 4 (sfpu_reciprocal_iter<2> of ckernel_sfpu_recip.h; a copy, to merge with the
/// reciprocal's kernel): the SFPU's estimate and two Newton steps `y = y * (2 - x * y)`, with the 2.0 in programmable
/// constant 0. LReg 1, 5 and 6 are used on the way.
#[inline(always)]
fn reciprocal_iter_2() {
    tti!(SfpARecip { src: 1, dest: 4, mode: RecipMode::Recip });
    // t = x * y - 2, the step's factor negated, in LReg 6: where x is zero or infinite it is a NaN, which the compare
    // below takes as not negative.
    tti!(SfpMad { a: 1, b: 4, c: LREG_PRGM0, dest: 6, mode: MAD_NEGATE_C });
    // y1 = y * -t - 0, in LReg 5.
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
    tti!(SfpMad { a: 6, b: 4, c: 5, dest: 5, mode: MAD_NEGATE_A });
    // Where t < 0, the second step: -t = 2 - x * y1 in LReg 1, and y = y1 * -t - 0.
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: SFPPUSHC_PUSH });
    tti!(SfpGt { imm: 0, src: 6, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpMad { a: 1, b: 5, c: LREG_PRGM0, dest: 1, mode: MAD_NEGATE_A });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
    tti!(SfpMad { a: 5, b: 1, c: 6, dest: 4, mode: MAD_NONE });
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: SFPPOPC_POP });
}

/// LReg `lreg` takes the 16 bits Dst holds of each datum of vector `index` past the row counter, as they are.
const fn dst_load_bits(lreg: u32, index: u32) -> SfpLoad {
    SfpLoad { lreg, format: SfpFormat::UInt16, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * index }
}

/// Every lane's flag set again, with lane enabling by the flags as it is: the end of a condition, as the whole-tile
/// form writes it.
const FLAGS_SET: SfpEnCc = SfpEnCc { imm: 0, dest: 0, mode: ENCC_NONE };

/// A whole BF16 tile to its tanhshrink (calculate_tanhshrink_bf16, which is calculate_tanhshrink_bf16_scheduled): in
/// four passes of eight vectors, each vector to `max(m^3 (C3 + m (C4 + .. + m C8)), |x| - 1)` with `m = min(|x|, 3)`,
/// under `x`'s sign and rounded to BF16.
///
/// The C++ kernel is a list of instructions in an order that fills the SFPU's waits, and this is that list. A pass has
/// up to three vectors in hand: while one's polynomial builds up, the one before is rounded and stored and the one
/// after is loaded and clamped. A result that is a NaN comes out positive: the result's sign is cleared in the lanes
/// where the vector's bits in Dst have the sign and the whole exponent set and a mantissa bit beside them.
#[inline(never)]
fn calculate_bf16_tile() {
    for _ in 0..4 {
        // Vector 0 to LReg 0 and its m to LReg 1. Its polynomial builds up in LReg 2, C8, C7 and C6 through LReg 2 and
        // 4; C5, C4 and C3 go to LReg 7, 6 and 5 on the way and stay there for the pass.
        tti!(dst_load(0, 0));
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_IMM });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpSwap { a: 3, b: 1, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 2, b: 1, c: 4, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpLoadI { lreg: 7, format: ImmFormat::High16, imm: TILE_C5 >> 16 });
        tti!(SfpMad { a: 2, b: 1, c: 4, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 7, format: ImmFormat::Low16, imm: TILE_C5 & 0xffff });
        tti!(SfpLoadI { lreg: 6, format: ImmFormat::High16, imm: TILE_C4 >> 16 });
        tti!(SfpMad { a: 2, b: 1, c: 7, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 6, format: ImmFormat::Low16, imm: TILE_C4 & 0xffff });
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::High16, imm: TILE_C3 >> 16 });
        tti!(SfpMad { a: 2, b: 1, c: 6, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::Low16, imm: TILE_C3 & 0xffff });
        tti!(SfpMad { a: 2, b: 1, c: 5, dest: 2, mode: MAD_NONE });
        // |x| - 1 in LReg 3, while vector 1 comes to LReg 4 and the polynomial takes its three last factors.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 3, mode: SETSGN_IMM });
        tti!(dst_load(4, 1));
        tti!(SfpMad { a: 2, b: 1, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: LREG_ONE, c: LREG_NEG_ONE, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: 1, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: 1, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        // The larger of the two in LReg 2. Vector 1's m to LReg 3.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSwap { a: 3, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpSetSgn { imm: 0, src: 4, dest: 3, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 1, b: 3, mode: SWAP_MIN_MAX });
        // Vector 0's result, LReg 2 under x's sign, in LReg 0; and the sign off again where it is a negative NaN.
        tti!(dst_load_bits(1, 0));
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 2, dest: 1, mode: 0 });
        tti!(SfpAnd { imm: 2, src: 1, dest: 2, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 1: the polynomial in LReg 2 on m in LReg 3, |x| - 1 in LReg 1. Vector 0, LReg 0, is rounded and
        // stored. Vector 2 comes to LReg 3, its m to LReg 2. Vector 1's result ends in LReg 4, its bits in LReg 0.
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 2, b: 3, c: 1, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 2, b: 3, c: 1, dest: 2, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 4, dest: 1, mode: SETSGN_IMM });
        tti!(SfpMad { a: 2, b: 3, c: 7, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: LREG_ONE, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: 3, c: 6, dest: 2, mode: MAD_NONE });
        tti!(nearest_bf16(0, 0));
        tti!(SfpMad { a: 2, b: 3, c: 5, dest: 2, mode: MAD_NONE });
        tti!(dst_store(0, 0));
        tti!(SfpMad { a: 2, b: 3, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load_bits(0, 1));
        tti!(SfpMad { a: 2, b: 3, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: 3, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(3, 2));
        tti!(SfpSwap { a: 1, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 4, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 3, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 1, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 1, dest: 0, mode: 0 });
        tti!(SfpAnd { imm: 1, src: 0, dest: 1, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 4, dest: 4, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 2: the polynomial in LReg 0 on m in LReg 2, |x| - 1 in LReg 1. Vector 1, LReg 4, is rounded and
        // stored. Vector 3 comes to LReg 0, its m to LReg 2. Vector 2's result ends in LReg 3, its bits in LReg 4.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 0, b: 2, c: 1, dest: 0, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 0, b: 2, c: 1, dest: 0, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 3, dest: 1, mode: SETSGN_IMM });
        tti!(SfpMad { a: 0, b: 2, c: 7, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: LREG_ONE, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 2, c: 6, dest: 0, mode: MAD_NONE });
        tti!(nearest_bf16(4, 4));
        tti!(SfpMad { a: 0, b: 2, c: 5, dest: 0, mode: MAD_NONE });
        tti!(dst_store(4, 1));
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(dst_load_bits(4, 2));
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(0, 3));
        tti!(SfpSwap { a: 1, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 3, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 1, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 1, dest: 4, mode: 0 });
        tti!(SfpAnd { imm: 1, src: 4, dest: 1, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 3, dest: 3, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 3: the polynomial in LReg 1 on m in LReg 2, |x| - 1 in LReg 4. Vector 2, LReg 3, is rounded and
        // stored. Vector 4 comes to LReg 1, its m to LReg 2. Vector 3's result ends in LReg 0, its bits in LReg 3.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 1, b: 2, c: 4, dest: 1, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 4, mode: SETSGN_IMM });
        tti!(SfpMad { a: 1, b: 2, c: 7, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 4, b: LREG_ONE, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 2, c: 6, dest: 1, mode: MAD_NONE });
        tti!(nearest_bf16(3, 3));
        tti!(SfpMad { a: 1, b: 2, c: 5, dest: 1, mode: MAD_NONE });
        tti!(dst_store(3, 2));
        tti!(SfpMad { a: 1, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(dst_load_bits(3, 3));
        tti!(SfpMad { a: 1, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(1, 4));
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 4, dest: 3, mode: 0 });
        tti!(SfpAnd { imm: 4, src: 3, dest: 4, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 4: the polynomial in LReg 3 and then LReg 0, on m in LReg 2, |x| - 1 in LReg 4. Vector 3, LReg 0, is
        // rounded and stored. Vector 5 comes to LReg 0, its m to LReg 2. Vector 4's result ends in LReg 1, its bits
        // in LReg 3.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 4, mode: SETSGN_IMM });
        tti!(SfpMad { a: 3, b: 2, c: 7, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 4, b: LREG_ONE, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: 2, c: 6, dest: 3, mode: MAD_NONE });
        tti!(nearest_bf16(0, 0));
        tti!(SfpMad { a: 3, b: 2, c: 5, dest: 3, mode: MAD_NONE });
        tti!(dst_store(0, 3));
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(dst_load_bits(3, 4));
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(0, 5));
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 1, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 4, dest: 3, mode: 0 });
        tti!(SfpAnd { imm: 4, src: 3, dest: 4, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 1, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 5, as vector 4 with LReg 0 and 1 exchanged.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 4, mode: SETSGN_IMM });
        tti!(SfpMad { a: 3, b: 2, c: 7, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 4, b: LREG_ONE, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: 2, c: 6, dest: 3, mode: MAD_NONE });
        tti!(nearest_bf16(1, 1));
        tti!(SfpMad { a: 3, b: 2, c: 5, dest: 3, mode: MAD_NONE });
        tti!(dst_store(1, 4));
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(dst_load_bits(3, 5));
        tti!(SfpMad { a: 1, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpMad { a: 1, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(1, 6));
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 4, dest: 3, mode: 0 });
        tti!(SfpAnd { imm: 4, src: 3, dest: 4, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 6, as vector 4.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 4, mode: SETSGN_IMM });
        tti!(SfpMad { a: 3, b: 2, c: 7, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 4, b: LREG_ONE, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: 2, c: 6, dest: 3, mode: MAD_NONE });
        tti!(nearest_bf16(0, 0));
        tti!(SfpMad { a: 3, b: 2, c: 5, dest: 3, mode: MAD_NONE });
        tti!(dst_store(0, 5));
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(dst_load_bits(3, 6));
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(dst_load(0, 7));
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_BOUND >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_BOUND & 0xffff });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 1, mode: SETSGN_FROM_DEST });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MIN_MAX });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpXor { imm: 0, src: 4, dest: 3, mode: 0 });
        tti!(SfpAnd { imm: 4, src: 3, dest: 4, mode: SFPAND_USE_VB });
        tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 1, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 7: the polynomial in LReg 3 on m in LReg 2, |x| - 1 in LReg 4. No vector follows, so its bits and the
        // mask take the LRegs of C4 and C3, done with, and its sign and NaN steps come at once. Vector 6, LReg 1, is
        // rounded meanwhile.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: TILE_C8 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C7 >> 16 });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Low16, imm: TILE_C8 & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C7 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: TILE_C6 >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Low16, imm: TILE_C6 & 0xffff });
        tti!(SfpMad { a: 3, b: 2, c: 4, dest: 3, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 4, mode: SETSGN_IMM });
        tti!(SfpMad { a: 3, b: 2, c: 7, dest: 3, mode: MAD_NONE });
        tti!(SfpMad { a: 4, b: LREG_ONE, c: LREG_NEG_ONE, dest: 4, mode: MAD_NONE });
        tti!(SfpMad { a: 3, b: 2, c: 6, dest: 3, mode: MAD_NONE });
        tti!(dst_load_bits(6, 7));
        tti!(SfpMad { a: 3, b: 2, c: 5, dest: 3, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 5, format: ImmFormat::UInt16, imm: SIGN_AND_EXPONENT });
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        tti!(SfpXor { imm: 0, src: 5, dest: 6, mode: 0 });
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
        tti!(SfpAnd { imm: 5, src: 6, dest: 5, mode: SFPAND_USE_VB });
        tti!(SfpMad { a: 3, b: 2, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
        tti!(nearest_bf16(1, 1));
        tti!(SfpSwap { a: 4, b: 2, mode: SWAP_MAX_MIN });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(SfpSetCc { imm: 0, src: 5, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpSetCc { imm: 0, src: 6, dest: 0, mode: SETCC_NE0 });
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(FLAGS_SET);
        // Vector 7 rounded, to LReg 2, and the two stored.
        tti!(nearest_bf16(0, 2));
        tti!(dst_store(1, 6));
        tti!(dst_store(2, 7));
        // The schedule's load of the next vector's bits, which nothing reads, and the row counter past the eight
        // vectors: 16 rows, at most 15 an instruction.
        tti!(dst_load_bits(4, 8));
        tti!(IncRwc { cr: 0, d: 7, b: 0, a: 0 });
        tti!(IncRwc { cr: 0, d: 7, b: 0, a: 0 });
        tti!(IncRwc { cr: 0, d: 2, b: 0, a: 0 });
    }
}
