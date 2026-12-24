// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sinh, as sfpu_operations.h dispatches it: calculate_sinh, behind the init with sinh_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::hyperbolic::sinh_init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::hyperbolic::calculate_sinh(c.iterations, c.fp32_dest()));
}
