// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The Heaviside step function of a float tile (ckernel_sfpu_heaviside.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// 0.5, as the BF16 immediate of SFPLOADI and SFPADDI.
const HALF: u32 = 0x3f00;

/// `iterations` vectors to their step (calculate_heaviside): 0.0 for a set sign bit, 1.0 for a clear one, and
/// `value`, an FP32 bit pattern, where the vector holds a zero of either sign. A NaN gives 0.0 or 1.0 by its sign
/// bit.
pub fn calculate(iterations: u32, value: u32) {
    load_float(3, value);
    for _ in 0..iterations {
        tti!(dst_load(1, 0));
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::Bf16, imm: HALF });
        // sfpi's copysgn(0.5, v): SFPSETSGN takes the sign from `dest` and writes the result over it, so it works
        // on a copy of the value, which the test for zero still needs.
        tti!(SfpMov { src: 1, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpSetSgn { imm: 0, src: 2, dest: 0, mode: SETSGN_FROM_DEST });
        // -0.5 or 0.5, plus 0.5. No SFPNOP follows: the next two instructions do not read the sum.
        tti!(SfpAddI { imm: HALF, dest: 0, mode: MAD_NONE });
        // The magnitude, for the test for zero: SFPSETCC on the value itself is unspecified for -0.0.
        tti!(SfpAbs { imm: 0, src: 1, dest: 1, mode: SFPABS_FLOAT });
        tti!(SfpSetCc { imm: 0, src: 1, dest: 0, mode: SETCC_EQ0 });
        tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
