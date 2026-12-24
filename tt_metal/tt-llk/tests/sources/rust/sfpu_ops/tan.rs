// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::tan, as sfpu_operations.h dispatches it: calculate_tangent, behind the init with tangent_init as its
// callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::trigonometry::tangent_init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::trigonometry::tangent(c.iterations, c.fp32_dest()));
}
