// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sqrt_custom, as sfpu_operations.h dispatches it: calculate_sqrt_custom, the test's own loop around the
// kernel (sfpu_test_helpers.h), behind the init with no part of its own (the dispatcher's bare init, under
// SfpuType::unused).

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

/// The kernel on each of `iterations` vectors (calculate_sqrt_custom): sfpu_sqrt_custom works on one vector that its
/// caller loads and stores, and this loop is the caller that asks it for NaN at -infinity.
fn calculate_sqrt_custom(iterations: u32) {
    for _ in 0..iterations {
        tti!(sfpu::dst_load(0, 0));
        sfpu::sqrt_custom::sqrt_custom();
        tti!(sfpu::dst_store(0, 0));
        tti!(sfpu::NEXT_VECTOR);
    }
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || calculate_sqrt_custom(c.iterations));
}
