// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::relu_min, as sfpu_operations.h dispatches it: _relu_min_ behind the init with no part of its own, on
// integers with the variant's lower bound when the math format is Int32, else on floats with the test's lower bound.

use crate::llk::helpers::defs::format;

/// The lower bound on floats, 5.0, as FP32 bits.
const THRESHOLD: u32 = 0x40a0_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    if c.math == format::INT32 {
        // The lower bound on integers is RELU_MIN_INT_THRESHOLD, a two's-complement value.
        sfpu_frame::apply(dst_index, vector_mode(c), || {
            sfpu::relu::relu_min_int(c.iterations, c.relu_min_int_threshold)
        });
    } else {
        sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::relu::relu_min(c.iterations, THRESHOLD));
    }
}
