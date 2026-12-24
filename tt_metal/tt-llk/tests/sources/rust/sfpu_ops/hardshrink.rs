// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::hardshrink, as sfpu_operations.h dispatches it: calculate_hardshrink with the test's λ, behind the init
// with no part of its own.

/// lambda, 0.5, as FP32 bits.
const LAMBDA: u32 = 0x3f00_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::hardshrink::calculate(c.iterations, c.fp32_dest(), LAMBDA));
}
