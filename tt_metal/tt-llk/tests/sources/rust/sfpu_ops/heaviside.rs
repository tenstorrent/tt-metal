// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::heaviside, as sfpu_operations.h dispatches it: calculate_heaviside with the test's value for a zero, behind
// the init with no part of its own.

/// calculate_heaviside's `value`, what a zero becomes: 0.5, as FP32 bits.
const VALUE: u32 = 0x3f00_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::heaviside::calculate(c.iterations, VALUE));
}
