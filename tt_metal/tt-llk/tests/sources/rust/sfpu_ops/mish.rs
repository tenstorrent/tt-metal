// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::mish, as sfpu_operations.h dispatches it: calculate_mish behind the init with mish_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::mish::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::mish::calculate(c.iterations, c.approx_mode != 0, c.fp32_dest())
    });
}
