// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Negation of a float tile (ckernel_sfpu_negative.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors negated (_calculate_negative_).
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        tti!(SfpMov { src: 0, dest: 0, mode: MOV_NEGATE });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
