// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::relu_max, as sfpu_operations.h dispatches it: _relu_max_ on floats with the variant's upper bound, behind
// the init with no part of its own.

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::relu::relu_max(c.iterations, c.relu_max_threshold));
}
