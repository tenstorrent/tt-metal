// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::tanhshrink, as sfpu_operations.h dispatches it: calculate_tanhshrink for the variant's Dst format, behind
// the init with tanhshrink_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::tanhshrink::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::tanhshrink::calculate(c.iterations, c.fp32_dest()));
}
