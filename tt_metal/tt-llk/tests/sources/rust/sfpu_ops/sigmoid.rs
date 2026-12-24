// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sigmoid, as sfpu_operations.h dispatches it: calculate_sigmoid, behind the init with sigmoid_init as its
// callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::sigmoid::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::sigmoid::calculate(c.approx_mode != 0, c.fp32_dest(), c.iterations)
    });
}
