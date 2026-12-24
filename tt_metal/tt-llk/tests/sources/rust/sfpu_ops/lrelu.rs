// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::lrelu, as sfpu_operations.h dispatches it: _calculate_lrelu_ with the test's slope, behind the init with
// no part of its own.

/// The slope below zero, 0.1, as FP32 bits.
const SLOPE: u32 = 0x3dcc_cccd;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::relu::lrelu(c.iterations, SLOPE));
}
