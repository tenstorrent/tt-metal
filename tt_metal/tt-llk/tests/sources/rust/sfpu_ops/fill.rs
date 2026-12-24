// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::fill, as sfpu_operations.h dispatches it: _calculate_fill_ with the test's fill value, behind the init with
// no part of its own.

/// call_unary_sfpu_operation's fill_const_value, 5.0, as FP32 bits.
const FILL_VALUE: u32 = 0x40a0_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::fill::calculate(c.iterations, FILL_VALUE));
}
