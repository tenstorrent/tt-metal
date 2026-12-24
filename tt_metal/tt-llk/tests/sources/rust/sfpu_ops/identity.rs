// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::identity, as sfpu_operations.h dispatches it on Blackhole: calculate_identity, behind the init with no part
// of its own (the dispatcher's bare init, under SfpuType::unused).

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::identity::calculate(c.iterations));
}
