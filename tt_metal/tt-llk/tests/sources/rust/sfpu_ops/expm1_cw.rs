// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::expm1_cw, as sfpu_operations.h dispatches it: calculate_expm1_cw, the test's own loop around the kernel's
// expm1_cw_clamped (sfpu_test_helpers.h), behind the init with no part of its own (the dispatcher's bare init, under
// SfpuType::unused).

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

/// `iterations` vectors to e to their power, less one (calculate_expm1_cw in sfpu_test_helpers.h): the compiled loop
/// loads a vector where expm1_cw_clamped reads it, LReg 3, and stores its result, LReg 0.
fn calculate_expm1_cw(iterations: u32) {
    for _ in 0..iterations {
        tti!(sfpu::dst_load(3, 0));
        sfpu::expm1_cw::clamped();
        tti!(sfpu::dst_store(0, 0));
        tti!(sfpu::NEXT_VECTOR);
    }
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || calculate_expm1_cw(c.iterations));
}
