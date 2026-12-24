// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Threshold of a float tile: values at or below a threshold are replaced (ckernel_sfpu_threshold.h). The
//! operation's init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// In `iterations` vectors, every value `<= threshold` becomes `value`; both are FP32 bit patterns
/// (_calculate_threshold_).
pub fn calculate(iterations: u32, threshold: u32, value: u32) {
    load_float(2, threshold);
    load_float(1, value);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        tti!(SfpLe { imm: 0, src: 2, dest: 0, mode: SFPCMP_SET_CC });
        tti!(dst_store(1, 0));
        tti!(ALL_LANES);
        tti!(NEXT_VECTOR);
    }
}
