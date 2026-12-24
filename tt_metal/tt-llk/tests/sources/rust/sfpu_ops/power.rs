// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::power, as sfpu_operations.h dispatches it: calculate_unary_power with the test's exponent, behind the init
// with sfpu_unary_pow_init as its callback.

/// The exponent the tile is raised to (call_unary_sfpu_operation's `exponent`), 2.0, as FP32 bits.
const EXPONENT: u32 = 0x4000_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::unary_power::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::unary_power::calculate(c.iterations, c.fp32_dest(), EXPONENT)
    });
}
