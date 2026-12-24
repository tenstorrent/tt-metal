// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::hardtanh, as sfpu_operations.h dispatches it: calculate_hardtanh with the test's bounds, behind the init
// with no part of its own.

/// CLAMP_MIN_FP32 and CLAMP_MAX_FP32: the bounds, -1.0 and 1.0, as FP32 bits.
const CLAMP_MIN_FP32: u32 = 0xbf80_0000;
const CLAMP_MAX_FP32: u32 = 0x3f80_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::hardtanh::calculate(c.iterations, CLAMP_MIN_FP32, CLAMP_MAX_FP32)
    });
}
