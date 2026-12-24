// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::prelu, as sfpu_operations.h dispatches it: calculate_prelu with the test's slope, behind the init with no
// part of its own.

/// call_unary_sfpu_operation's slope of the values below zero, 0.25, as FP32 bits.
const SLOPE: u32 = 0x3e80_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::prelu::calculate(c.iterations, SLOPE));
}
