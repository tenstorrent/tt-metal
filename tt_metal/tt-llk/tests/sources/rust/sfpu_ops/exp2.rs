// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::exp2, as sfpu_operations.h dispatches it: calculate_exp2 behind the init with exp2_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::exp2::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::exp2::calculate(c.iterations, c.approx_mode != 0, c.fp32_dest())
    });
}
