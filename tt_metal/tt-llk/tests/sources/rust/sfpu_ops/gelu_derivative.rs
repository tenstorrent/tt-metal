// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::gelu_derivative, as sfpu_operations.h dispatches it: calculate_gelu_derivative_polynomial, behind the init
// with gelu_derivative_polynomial_init as its callback, both with the variant's approximation mode.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::gelu::derivative_init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::gelu::calculate_derivative(c.approx_mode != 0, c.fp32_dest(), c.iterations)
    });
}
