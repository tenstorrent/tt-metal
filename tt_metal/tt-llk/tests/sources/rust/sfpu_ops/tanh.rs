// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::tanh, as sfpu_operations.h dispatches it: calculate_tanh, behind the init with tanh_init as its callback,
// both in the variant's approximation mode and for its Dst format.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::tanh::init(c.approx_mode != 0, c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::tanh::calculate(c.iterations, c.approx_mode != 0, c.fp32_dest())
    });
}
