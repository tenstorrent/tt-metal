// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::selu, as sfpu_operations.h dispatches it: calculate_selu with the test's scale and alpha, behind the init
// with no callback, which for this operation is the SFPU control write and then selu_init.

/// call_unary_sfpu_operation's scale, about 1.0507, and alpha, about 1.6733, as FP32 bits.
const SCALE: u32 = 0x3f86_7d5f;
const ALPHA: u32 = 0x3fd6_2d7d;

pub fn init(_c: &Config) {
    sfpu_frame::init_once();
    sfpu::selu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::selu::calculate(c.iterations, c.fp32_dest(), SCALE, ALPHA));
}
