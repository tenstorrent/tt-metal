// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::log1p, as sfpu_operations.h dispatches it: calculate_log1p, behind the init with log1p_init as its
// callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::log1p::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::log1p::calculate(c.iterations, c.fp32_dest()));
}
