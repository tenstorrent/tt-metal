// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::gelu, as sfpu_operations.h dispatches it: calculate_gelu, behind the init with gelu_init as its callback,
// both with the variant's approximation mode and Dst format.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::gelu::init(c.approx_mode != 0, c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::gelu::calculate(c.approx_mode != 0, c.fp32_dest(), c.iterations)
    });
}
