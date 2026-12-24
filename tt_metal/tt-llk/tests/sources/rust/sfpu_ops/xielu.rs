// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::xielu, as sfpu_operations.h dispatches it: calculate_xielu with the test's two alphas, behind the init
// with xielu_init as its callback.

/// call_unary_sfpu_operation's alpha_p and alpha_n, both 1.0, as FP32 bits.
const ALPHA_P: u32 = 0x3f80_0000;
const ALPHA_N: u32 = 0x3f80_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::xielu::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::xielu::calculate(c.iterations, c.fp32_dest(), ALPHA_P, ALPHA_N)
    });
}
