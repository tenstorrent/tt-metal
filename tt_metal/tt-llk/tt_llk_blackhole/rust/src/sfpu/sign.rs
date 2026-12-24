// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Sign of a float tile: -1, 0 or 1 (ckernel_sfpu_sign.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors to their sign (calculate_sign): 1.0 with the value's sign bit, and 0.0 where the value is a
/// zero of either sign. A NaN gives 1.0 or -1.0 by its sign bit.
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The magnitude, for the test for zero: SFPSETCC on the value itself is unspecified for -0.0. It is taken
        // before the value's LReg is overwritten.
        tti!(SfpAbs { imm: 0, src: 0, dest: 1, mode: SFPABS_FLOAT });
        // sfpi's copysgn(1.0, v): SFPSETSGN takes the sign from `dest`, the value, and writes the result over it.
        tti!(SfpSetSgn { imm: 0, src: LREG_ONE, dest: 0, mode: SETSGN_FROM_DEST });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
