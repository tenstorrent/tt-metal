// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::erf, as sfpu_operations.h dispatches it: calculate_erf behind erf_init (the init with a callback: the SFPU
// control write and a counter reset, then the operation's own init).

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::erf::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::erf::calculate(c.approx_mode != 0, c.iterations, c.fp32_dest())
    });
}
