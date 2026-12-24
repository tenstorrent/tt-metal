// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::rpow, as sfpu_operations.h dispatches it: calculate_rpow with the test's base, behind the init with
// sfpu_binary_pow_init as its callback.

/// The base raised to the tile's values (call_unary_sfpu_operation's `base`), 2.0, as FP32 bits.
const BASE: u32 = 0x4000_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::rpow::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::rpow::calculate(c.iterations, c.fp32_dest(), BASE));
}
