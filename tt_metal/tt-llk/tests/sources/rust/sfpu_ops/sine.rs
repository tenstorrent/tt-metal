// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sine, as sfpu_operations.h dispatches it: calculate_sine, behind the init with sine_init as its
// callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::trigonometry::sine_init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::trigonometry::sine(c.iterations, c.fp32_dest()));
}
