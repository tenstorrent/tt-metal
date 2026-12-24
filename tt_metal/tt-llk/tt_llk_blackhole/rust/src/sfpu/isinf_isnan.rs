// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The class of each value of a float tile: 1.0 where the value is infinite, positive infinite, negative infinite,
//! NaN or finite, and 0.0 elsewhere (ckernel_sfpu_isinf_isnan.h). The operations' init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// The test a call makes of each value: the C++ kernel's `operation` template argument, one per `SfpuType` it takes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    IsInf,
    IsPosInf,
    IsNegInf,
    IsNan,
    IsFinite,
}

/// -255 as SFPIADD's 12-bit immediate: 255 is the exponent field of an infinity and of a NaN.
const MINUS_255: u32 = (-255i32 as u32) & 0xfff;

/// Of the lanes flagged, those where the value in LReg 0 has its sign bit clear (`SETCC_NE0`: sfpi's `is_pos`) or set
/// (`SETCC_EQ0`: `is_neg`). The test is of the count of the value's leading zeros, which LReg 1 takes.
macro_rules! sign_test {
    ($lz_test:expr) => {
        tti!(SfpLz { imm: 0, src: 0, dest: 1, mode: SFPLZ_CC_NONE });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: $lz_test });
    };
}

/// Of the lanes flagged, those where the value in LReg 0 has an exponent field of 255 and a mantissa that is zero
/// (`SETCC_EQ0`: sfpi's `is_inf`) or is not (`SETCC_NE0`: `is_nan`). LReg 1 takes the exponent, and LReg 0 the
/// mantissa in place of the value.
macro_rules! exponent_255_and_mantissa {
    ($mantissa_test:expr) => {
        tti!(SfpExExp { imm: 0, src: 0, dest: 1, mode: SFPEXEXP_NODEBIAS });
        // `exponent >= 255` as the sign of `exponent - 255`.
        tti!(SfpIAdd { imm: MINUS_255, src: 1, dest: 1, mode: IADD_IMM | IADD_CC_GTE0 });
        tti!(SfpExMan { imm: 0, src: 0, dest: 0, mode: SFPEXMAN_PAD9 });
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: $mantissa_test });
    };
}

/// In `iterations` vectors, 1.0 where the value passes `operation`'s test and 0.0 elsewhere
/// (_calculate_sfpu_isinf_isnan_).
pub fn calculate(operation: Operation, iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        match operation {
            Operation::IsInf => {
                exponent_255_and_mantissa!(SETCC_EQ0);
            }
            Operation::IsPosInf => {
                sign_test!(SETCC_NE0);
                exponent_255_and_mantissa!(SETCC_EQ0);
            }
            Operation::IsNegInf => {
                sign_test!(SETCC_EQ0);
                exponent_255_and_mantissa!(SETCC_EQ0);
            }
            Operation::IsNan => {
                exponent_255_and_mantissa!(SETCC_NE0);
            }
            Operation::IsFinite => {
                // sfpi's `is_finite`: `exponent < 255` as the sign of `exponent - 255`, the flag SFPIADD sets by
                // default. Nothing reads the value again, so the exponent takes its place in LReg 0.
                tti!(SfpExExp { imm: 0, src: 0, dest: 0, mode: SFPEXEXP_NODEBIAS });
                tti!(SfpIAdd { imm: MINUS_255, src: 0, dest: 0, mode: IADD_IMM });
            }
        }
        // The result goes in the value's LReg, after the test: 0.0 in every lane, flagged or not, then 1.0 in the
        // lanes the test left flagged.
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: LREG_ONE, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
