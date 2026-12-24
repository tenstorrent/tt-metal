// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::cast_fp32_to_fp16a, as sfpu_operations.h dispatches it: cast_fp32_to_fp16a, behind the init with no part of
// its own (the dispatcher's bare init, under SfpuType::unused).

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::cast_fp32_to_fp16a::calculate(c.iterations));
}
