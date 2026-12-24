// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::cbrt, as sfpu_operations.h dispatches it: calculate_cube_root, behind the init with cube_root_init as its
// callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::cbrt::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::cbrt::calculate(c.iterations, c.fp32_dest()));
}
