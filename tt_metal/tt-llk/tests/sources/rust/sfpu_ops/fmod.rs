// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::fmod, as sfpu_operations.h dispatches it: calculate_fmod, behind the init with init_fmod as its callback
// and the test's divisor and its reciprocal as that callback's arguments.

/// The divisor, 2.0, and its reciprocal, 0.5, as FP32 bits (init_fmod's `value` and `recip`).
const DIVISOR: u32 = 0x4000_0000;
const DIVISOR_RECIP: u32 = 0x3f00_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::fmod::init(DIVISOR, DIVISOR_RECIP);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::fmod::calculate(c.iterations));
}
