// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::hardsigmoid, as sfpu_operations.h dispatches it: calculate_activation with ActivationType::Hardsigmoid,
// behind the init with hardsigmoid_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::activations::hardsigmoid_init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::activations::hardsigmoid(c.iterations));
}
