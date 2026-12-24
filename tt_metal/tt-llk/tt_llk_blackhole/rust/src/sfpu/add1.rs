// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! One added to a float tile (ckernel_sfpu_add1.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors plus one (calculate_add1).
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The C++ source's `1.0f + val` is `val + 1.0f` to sfpi: the vector is SFPADD's `b`, and the addend is read
        // from the constant LReg that holds 1.0, in place. `a` is that LReg too, as in every SFPADD (1.0 * b + c).
        tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        // The compiler puts no SFPNOP between the add and the store of its result.
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
