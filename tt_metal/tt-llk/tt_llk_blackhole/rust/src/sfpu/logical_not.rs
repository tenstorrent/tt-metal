// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Logical not of a float tile: 1.0 where a value is zero, 0.0 elsewhere (ckernel_sfpu_logical_not.h). Of the C++
//! kernel's three data layouts this is the default one, floats; its UInt16 and Int32 layouts are not here. The
//! operation's init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// In `iterations` vectors, 1.0 where the value is zero, of either sign, and 0.0 elsewhere (calculate_logical_not
/// with `InstrModLoadStore::DEFAULT`).
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The sign cleared, so that -0.0 passes the test, which is of all 32 bits.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_EQ0 });
        // The result goes in the value's LReg, after the test: 0.0 in every lane, flagged or not, then 1.0 in the
        // lanes the test left flagged.
        tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpMov { src: LREG_ONE, dest: 0, mode: MOV_NONE });
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
