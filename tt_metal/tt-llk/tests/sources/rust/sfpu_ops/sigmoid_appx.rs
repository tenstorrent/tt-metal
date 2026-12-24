// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sigmoid_appx, as sfpu_operations.h dispatches it: calculate_sigmoid_appx, behind the init with
// sigmoid_appx_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::sigmoid_appx::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::sigmoid_appx::calculate(c.iterations));
}
