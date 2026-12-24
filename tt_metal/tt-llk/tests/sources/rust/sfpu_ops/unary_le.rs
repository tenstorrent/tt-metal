// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::unary_le, as sfpu_operations.h dispatches it: calculate_unary_le with the test's scalar, behind the init
// with no part of its own.

/// The scalar the tile is compared with (call_unary_sfpu_operation's `value`), 0.5, as FP32 bits.
const VALUE: u32 = 0x3f00_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::unary_comp::calculate(c.iterations, sfpu::unary_comp::Comparison::Le, VALUE)
    });
}
