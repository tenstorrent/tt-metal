// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::gelu_tanh, as sfpu_operations.h dispatches it: calculate_gelu_tanh, behind the init with gelu_tanh_init as
// its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::gelu_tanh::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::gelu_tanh::calculate(c.iterations, c.fp32_dest()));
}
