// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A float tile read from Dst and stored back unchanged (ckernel_sfpu_identity.h). Of the C++ header's two kernels
//! this is the float one, calculate_identity. The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors through LReg 0 and back to where they were read (calculate_identity).
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
