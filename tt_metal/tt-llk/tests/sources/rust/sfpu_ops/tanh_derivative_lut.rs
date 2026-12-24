// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::tanh_derivative_lut, as sfpu_operations.h dispatches it: _calculate_tanh_derivative_ with
// WITH_PRECOMPUTED_TANH 0 (tanh from the table), behind the init with tanh_derivative_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::tanh_derivative::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::tanh_derivative::calculate(c.iterations));
}
