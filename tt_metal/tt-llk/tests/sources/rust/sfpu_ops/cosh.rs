// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::cosh, as sfpu_operations.h dispatches it: calculate_cosh, behind the init with cosh_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::hyperbolic::cosh_init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::hyperbolic::calculate_cosh(c.iterations, c.fp32_dest()));
}
