// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::i1, as sfpu_operations.h dispatches it: calculate_i1 with the variant's approximation mode and Dst
// width, behind the init with i1_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::i1::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::i1::calculate(c.approx_mode != 0, c.iterations, c.fp32_dest())
    });
}
