// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::expm1, as sfpu_operations.h dispatches it: calculate_expm1 behind the init with expm1_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::expm1::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::expm1::calculate(c.iterations, c.fp32_dest()));
}
