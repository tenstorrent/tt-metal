// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::threshold, as sfpu_operations.h dispatches it: _calculate_threshold_ with the test's threshold and value,
// behind the init with no part of its own.

/// The threshold, 5.0, and the value that replaces what is at or below it, 10.0, as FP32 bits.
const THRESHOLD: u32 = 0x40a0_0000;
const VALUE: u32 = 0x4120_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::threshold::calculate(c.iterations, THRESHOLD, VALUE));
}
