// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::relu_min, as sfpu_operations.h dispatches it: _relu_min_ with the test's lower bound, behind the init with
// no part of its own.

/// The lower bound on floats, 5.0, as FP32 bits.
const THRESHOLD: u32 = 0x40a0_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::relu::relu_min(c.iterations, THRESHOLD));
}
