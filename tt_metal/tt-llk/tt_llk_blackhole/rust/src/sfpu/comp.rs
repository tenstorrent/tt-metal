// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Comparison of a tile with zero, written as one where it holds and zero where it does not (ckernel_sfpu_comp.h).
//! Of the C++ header's set these are the float kernel (calculate_comp) and the Int32 kernel (calculate_comp_int),
//! each for the six comparisons.
//!
//! Neither kernel selects lanes: a compare gives a mask in an LReg (all ones or all zeros a lane), or the answer is
//! a bit of the value, and one store a vector writes it. That store steps the row counter itself.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::kernels::math_common;

/// The comparison with zero (the C++ kernels' `COMP_MODE`, one of six `SfpuType`s).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CompMode {
    EqualZero,
    NotEqualZero,
    LessThanZero,
    GreaterThanZero,
    LessThanEqualZero,
    GreaterThanEqualZero,
}

/// The row counters to zero (equal_zero_init, and the other five comparisons' inits, which are the same). Follows
/// the frame's `init`.
pub fn init() {
    math_common::reset_counters();
}

/// The bounds the float compares are against, as FP32 bit patterns.
const NEG_FLT_MIN: u32 = 0x8080_0000; // -FLT_MIN, the largest negative normal
const MAX_DENORM_BITS: u32 = 0x007f_ffff; // the largest positive denormal
const INF: u32 = 0x7f80_0000; // +infinity

/// `iterations` float vectors to 1.0 where the comparison `mode` with zero holds and 0.0 where it does not
/// (calculate_comp). Both zeros equal zero, and a NaN of either sign compares false but for `NotEqualZero`.
///
/// SFPLE and SFPGT order their operands as sign-magnitude words, so each mode is put as compares of that kind:
/// - equal, not equal: `|v| <= 0`, `|v| > 0`;
/// - greater, less: `0 - v` as an integer subtraction, which takes exactly the positive non-NaN `v` to the words at
///   or below -FLT_MIN, and exactly the negative non-NaN `v` to the words above the largest positive denormal;
/// - greater or equal, less or equal: two compares, `(-v <= 0) & (v <= +inf)` and `(v <= 0) & (-v <= +inf)`: the
///   first takes both zeros and the half-line, the second drops the NaN of that sign.
pub fn calculate(mode: CompMode, iterations: u32) {
    // The bound, once a call: LReg 1 for the single compares, LReg 2 beside the pair of operands for the double
    // ones. Zero and one are read from their constant LRegs.
    match mode {
        CompMode::EqualZero | CompMode::NotEqualZero => {}
        CompMode::GreaterThanZero => {
            tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: NEG_FLT_MIN >> 16 });
        }
        CompMode::LessThanZero => {
            tti!(SfpLoadI { lreg: 1, format: ImmFormat::UInt16, imm: MAX_DENORM_BITS & 0xffff });
            tti!(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: MAX_DENORM_BITS >> 16 });
        }
        CompMode::LessThanEqualZero | CompMode::GreaterThanEqualZero => {
            tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: INF >> 16 });
        }
    }
    for _ in 0..iterations {
        // The lanes' mask into LReg 0.
        match mode {
            CompMode::EqualZero => {
                tti!(dst_load(0, 0));
                tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
                tti!(SfpLe { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
            }
            CompMode::NotEqualZero => {
                tti!(dst_load(0, 0));
                tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
                tti!(SfpGt { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
            }
            CompMode::GreaterThanZero => {
                tti!(dst_load(0, 0));
                // 0 - v: SFPIADD subtracts `dest` from `src`.
                tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: 0, mode: IADD_SUB | IADD_CC_NONE });
                tti!(SfpLe { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_VD });
            }
            CompMode::LessThanZero => {
                tti!(dst_load(0, 0));
                tti!(SfpIAdd { imm: 0, src: LREG_ZERO, dest: 0, mode: IADD_SUB | IADD_CC_NONE });
                tti!(SfpGt { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_VD });
            }
            CompMode::GreaterThanEqualZero => {
                // The operand of the compare with zero is in LReg 0 and that of the compare with infinity in LReg 1:
                // here -v and v, so the vector is loaded into LReg 1.
                tti!(dst_load(1, 0));
                tti!(SfpMov { src: 1, dest: 0, mode: MOV_NEGATE });
                tti!(SfpLe { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
                tti!(SfpLe { imm: 0, src: 2, dest: 1, mode: SFPCMP_SET_VD });
                tti!(SfpAnd { imm: 0, src: 1, dest: 0, mode: SFPAND_USE_VB });
            }
            CompMode::LessThanEqualZero => {
                // The same with v in LReg 0 and -v in LReg 1.
                tti!(dst_load(0, 0));
                tti!(SfpMov { src: 0, dest: 1, mode: MOV_NEGATE });
                tti!(SfpLe { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
                tti!(SfpLe { imm: 0, src: 2, dest: 1, mode: SFPCMP_SET_VD });
                tti!(SfpAnd { imm: 0, src: 1, dest: 0, mode: SFPAND_USE_VB });
            }
        }
        // All ones or all zeros to the bits of 1.0 or of 0.0 (SFPAND here: LReg `imm` and `src`).
        tti!(SfpAnd { imm: 0, src: LREG_ONE, dest: 0, mode: SFPAND_USE_VB });
        tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
}

/// Shifts to the right, as SFPSHFT's 12-bit immediate: by 31 bits, the sign bit to bit 0 (SIGN_BIT_SHIFT), and by 5,
/// which takes bit 5 of a leading-zero count, set only in the count of zero, to bit 0 (LOG2_LZ_OF_ZERO).
const RIGHT_31: u32 = (-31i32 as u32) & 0xfff;
const RIGHT_5: u32 = (-5i32 as u32) & 0xfff;

/// Less the leading-zero count of zero, 32, as SFPIADD's 12-bit immediate (LZ_OF_ZERO).
const MINUS_LZ_OF_ZERO: u32 = (-32i32 as u32) & 0xfff;

/// `iterations` Int32 vectors to 1 where the comparison `mode` with zero holds and 0 where it does not
/// (calculate_comp_int), each as one bit shifted down to bit 0:
/// - greater, less or equal: the top bit of the compare's mask. SFPGT and SFPLE order sign-magnitude words, which
///   agrees with two's complement on the side of zero a word lies;
/// - less, greater or equal: the sign bit, and the sign bit of the complement;
/// - equal: bit 5 of the leading-zero count, which is 32 only for zero; not equal: the sign bit of the count less 32.
pub fn calculate_int(mode: CompMode, iterations: u32) {
    for _ in 0..iterations {
        tti!(SfpLoad { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        match mode {
            CompMode::GreaterThanZero => {
                tti!(SfpGt { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
                tti!(SfpShft { imm: RIGHT_31, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
            CompMode::LessThanEqualZero => {
                tti!(SfpLe { imm: 0, src: LREG_ZERO, dest: 0, mode: SFPCMP_SET_VD });
                tti!(SfpShft { imm: RIGHT_31, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
            CompMode::LessThanZero => {
                tti!(SfpShft { imm: RIGHT_31, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
            CompMode::GreaterThanEqualZero => {
                tti!(SfpNot { imm: 0, src: 0, dest: 0, mode: 0 });
                tti!(SfpShft { imm: RIGHT_31, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
            CompMode::EqualZero => {
                tti!(SfpLz { imm: 0, src: 0, dest: 0, mode: SFPLZ_CC_NONE });
                tti!(SfpShft { imm: RIGHT_5, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
            CompMode::NotEqualZero => {
                tti!(SfpLz { imm: 0, src: 0, dest: 0, mode: SFPLZ_CC_NONE });
                tti!(SfpIAdd { imm: MINUS_LZ_OF_ZERO, src: 0, dest: 0, mode: IADD_IMM | IADD_CC_NONE });
                tti!(SfpShft { imm: RIGHT_31, src: 0, dest: 0, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
            }
        }
        tti!(SfpStore { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
}
