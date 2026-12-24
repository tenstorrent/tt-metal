// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::celu, as sfpu_operations.h dispatches it: calculate_celu with the test's alpha and its reciprocal, behind
// the init with no callback, which for this operation is the SFPU control write and then celu_init.

/// call_unary_sfpu_operation's alpha, 1.0, and 1 / alpha, as FP32 bits.
const ALPHA: u32 = 0x3f80_0000;
const ALPHA_RECIP: u32 = 0x3f80_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init_once();
    sfpu::celu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::celu::calculate(c.iterations, c.fp32_dest(), ALPHA, ALPHA_RECIP)
    });
}
