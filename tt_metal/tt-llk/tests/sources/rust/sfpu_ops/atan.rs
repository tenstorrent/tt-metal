// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::atan, as sfpu_operations.h dispatches it: calculate_atan, behind the init with atan_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::inverse_trigonometry::atan_init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::inverse_trigonometry::calculate_atan(c.iterations, c.fp32_dest())
    });
}
