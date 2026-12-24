// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Comparison of a float tile with a scalar: 1.0 where it holds, 0.0 where it does not (ckernel_sfpu_unary_comp.h).
//! The operations' init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// How a value is compared with the scalar. The C++ header has a kernel for each: calculate_unary_gt, _ge, _lt, _le,
/// _eq and _ne.
#[derive(Clone, Copy)]
pub enum Comparison {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
}

/// The lanes the compare left out, in place of the ones it picked (sfpi's `v_else`).
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };

/// `iterations` vectors to 1.0 where the value `v` stands to the scalar `s` as `comparison` says, and to 0.0 where it
/// does not; `value` is the scalar's FP32 bit pattern (calculate_unary_gt and its five siblings).
///
/// The six C++ kernels make three tests between them, `v > s`, `v < s` and `v == s`: the kernels of Le, Ge and Ne
/// test for the opposite of their comparison and give 0.0 where that holds.
pub fn calculate(iterations: u32, comparison: Comparison, value: u32) {
    // The scalar, in LReg 1 for the whole call.
    load_float(1, value);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The kernel's `v_if`: the lanes where its test holds.
        match comparison {
            // v > s.
            Comparison::Gt | Comparison::Le => tti!(SfpGt { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC }),
            // v < s, as s > v.
            Comparison::Lt | Comparison::Ge => tti!(SfpGt { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC }),
            // v == s, as s <= v and then, in the lanes where that holds, v <= s.
            Comparison::Eq | Comparison::Ne => {
                tti!(SfpLe { imm: 0, src: 0, dest: 1, mode: SFPCMP_SET_CC });
                tti!(SfpLe { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
            }
        }
        // Those lanes take one of 1.0 and 0.0, read from its constant LReg, and the other lanes (`v_else`) the other.
        match comparison {
            Comparison::Gt | Comparison::Lt | Comparison::Eq => {
                tti!(SfpMov { src: LREG_ONE, dest: 0, mode: MOV_NONE });
                tti!(OTHER_LANES);
                tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
            }
            Comparison::Le | Comparison::Ge | Comparison::Ne => {
                tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
                tti!(OTHER_LANES);
                tti!(SfpMov { src: LREG_ONE, dest: 0, mode: MOV_NONE });
            }
        }
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
