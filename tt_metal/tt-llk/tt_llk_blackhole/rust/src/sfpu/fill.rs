// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A float tile filled with one value (ckernel_sfpu_fill.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors take the FP32 value of bit pattern `value` (_calculate_fill_).
pub fn calculate(iterations: u32, value: u32) {
    load_float(0, value);
    for _ in 0..iterations {
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}
