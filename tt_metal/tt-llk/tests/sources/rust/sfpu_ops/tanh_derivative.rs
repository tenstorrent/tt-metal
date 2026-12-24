// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::tanh_derivative, as sfpu_operations.h dispatches it: calculate_tanh_derivative_sech2 for the variant's Dst
// format, behind the init with tanh_derivative_sech2_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::tanh_derivative::sech2_init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::tanh_derivative::calculate_sech2(c.iterations, c.fp32_dest())
    });
}
