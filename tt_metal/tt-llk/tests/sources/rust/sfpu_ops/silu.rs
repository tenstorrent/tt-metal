// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::silu, as sfpu_operations.h dispatches it: calculate_silu, behind the init with silu_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::silu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::silu::calculate(c.fp32_dest(), c.iterations));
}
