// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::quick_gelu, as sfpu_operations.h dispatches it: calculate_quick_gelu, behind the init with quick_gelu_init
// as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::quick_gelu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::quick_gelu::calculate(c.iterations, c.fp32_dest()));
}
