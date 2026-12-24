// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::gelu_appx, as sfpu_operations.h dispatches it: calculate_gelu_appx, behind the init with gelu_init as its
// callback. The callback is the approximation mode's whatever the variant's mode: only that one loads the table
// the kernel looks up.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::gelu::init(true, c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::gelu::calculate_appx(c.iterations));
}
