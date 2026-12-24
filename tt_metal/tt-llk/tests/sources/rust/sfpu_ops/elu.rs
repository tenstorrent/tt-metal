// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::elu, as sfpu_operations.h dispatches it: calculate_elu with the test's slope, behind the init with no
// callback, which for this operation is the SFPU control write and then elu_init.

/// call_unary_sfpu_operation's slope of the negative side (alpha), 1.0, as FP32 bits.
const SLOPE: u32 = 0x3f80_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init_once();
    sfpu::elu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::elu::calculate(c.iterations, c.fp32_dest(), SLOPE));
}
