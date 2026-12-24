// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! e to the power of a vector, less one, by Cody-Waite range reduction (ckernel_sfpu_expm1_cw.h): the helper the
//! C++ ELU, CELU and SELU kernels share.
//!
//! With x = k * ln 2 + r, |r| <= ln 2 / 2: expm1(r) = r * h(r), h a minimax polynomial, and
//! exp(x) - 1 = (2^k - 1) + 2^k * expm1(r).
//!
//! Of the header's two polynomials this is the one of a build without `INP_FLOAT32`, of degree four.
use super::*;

// BF16 immediates of SFPADDI and the one-instruction SFPLOADI.
const BF16_NEG_87: u32 = 0xc2ae; // -87.0
const BF16_C231: u32 = 0x4b40; // c231, 1.5 * 2^23: a float this large has no fraction bits
const BF16_NEG_C231: u32 = 0xcb40; // -c231

// 1 / ln 2, and -ln 2 in two parts.
const CW_INV_LN2: u32 = 0x3fb8_aa3b; // 1.4426950408889634
const CW_NEG_LN2_HI: u32 = 0xbf31_7000; // -0.6931152343750000
const CW_NEG_LN2_LO: u32 = 0xb805_fdf4; // -3.19461832987e-05

// h's coefficients above the constant term, which is 1.
const CW_EXPM1_H_1: u32 = 0x3eff_ff2d; // 4.9999371171e-01
const CW_EXPM1_H_2: u32 = 0x3e2a_aa0e; // 1.6666433215e-01
const CW_EXPM1_H_TOP1: u32 = 0x3d2b_85d1; // 4.1875664145e-02
const CW_EXPM1_H_TOP0: u32 = 0x3c09_37d9; // 8.3751315251e-03

/// c231's bits less 127 (kC231Bias): subtracted from the bits of k + c231, it leaves k + 127, the biased exponent of
/// 2^k.
const C231_BIAS: u32 = 0x4b3f_ff81;

/// LReg 3, x, to exp(x) - 1 in LReg 0, with x clamped to at least -87 (expm1_cw_clamped, with its constants as
/// float literals). LReg 1 and 2 are used on the way. Only the low side is clamped: from x of about 88.4 on the
/// result is not exp(x) - 1, and the caller must overwrite those lanes or clamp x first.
#[inline(always)]
pub fn clamped() {
    // x = max(x, -87): the maximum stays in LReg 3 (SFPSWAP's `a`), and LReg 0 is free again.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_NEG_87 });
    tti!(SfpSwap { a: 3, b: 0, mode: SWAP_MIN_MAX });
    // tmp = x * inv_ln2 + c231: the sum's bits are c231's plus k. LReg 1 keeps it for the reconstruction.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_C231 });
    load_bits!(1, CW_INV_LN2);
    tti!(SfpMad { a: 3, b: 1, c: 0, dest: 1, mode: MAD_NONE });
    // k_f = tmp - c231, k as a float, in a copy.
    tti!(SfpMov { src: 1, dest: 2, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_C231, dest: 2, mode: MAD_NONE });
    // r = k_f * neg_ln2_hi + x, then r = r + k_f * neg_ln2_lo, which goes over k_f.
    load_bits!(0, CW_NEG_LN2_HI);
    tti!(SfpMad { a: 2, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    load_bits!(3, CW_NEG_LN2_LO);
    tti!(SfpMad { a: 2, b: 3, c: 0, dest: 2, mode: MAD_NONE });
    // h(r) by Horner's steps, in LReg 0 (PolynomialEvaluator::eval); the constant term is read from the LReg that
    // holds 1.0.
    load_bits!(0, CW_EXPM1_H_TOP0);
    load_bits!(3, CW_EXPM1_H_TOP1);
    tti!(SfpMad { a: 2, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    load_bits!(3, CW_EXPM1_H_2);
    tti!(SfpMad { a: 2, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    load_bits!(3, CW_EXPM1_H_1);
    tti!(SfpMad { a: 2, b: 0, c: 3, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 2, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
    // h = r * h: expm1(r), over r.
    tti!(SfpMul { a: 2, b: 0, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    // two_k = setexp(1.0, tmp's bits - kC231Bias): the difference is taken in the constant's LReg, where SFPSETEXP
    // reads the exponent and puts 2^k.
    load_bits!(0, C231_BIAS);
    tti!(SfpIAdd { imm: 0, src: 1, dest: 0, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetExp { imm: 0, src: LREG_ONE, dest: 0, mode: SETEXP_NONE });
    // (two_k - 1.0) + two_k * h, the -1.0 read from its constant LReg.
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_NEG_ONE, dest: 1, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 2, c: 1, dest: 0, mode: MAD_NONE });
}
