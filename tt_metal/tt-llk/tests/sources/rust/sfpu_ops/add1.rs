// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::add1, as sfpu_operations.h dispatches it: calculate_add1, behind the init with no part of its own (the
// dispatcher's bare init, under SfpuType::unused).

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::add1::calculate(c.iterations));
}
