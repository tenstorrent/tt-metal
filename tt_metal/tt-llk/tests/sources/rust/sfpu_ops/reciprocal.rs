// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::reciprocal, as sfpu_operations.h dispatches it: calculate_reciprocal behind recip_init (the init with a
// callback: the SFPU control write and a counter reset, then the operation's own init).

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::recip::init(c.approx_mode != 0, c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::recip::calculate(c.iterations, c.approx_mode != 0, c.fp32_dest())
    });
}
