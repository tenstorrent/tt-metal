// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::acos, as sfpu_operations.h dispatches it: calculate_acos, behind the init with no callback, which for
// this operation is the SFPU control write and acos_init for the variant's Dst format.

pub fn init(c: &Config) {
    sfpu_frame::init_once();
    sfpu::inverse_trigonometry::acos_init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::inverse_trigonometry::calculate_acos(c.iterations, c.fp32_dest())
    });
}
