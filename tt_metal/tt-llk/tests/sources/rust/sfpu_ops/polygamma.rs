// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::polygamma, as sfpu_operations.h dispatches it: calculate_polygamma with the variant's order and scale
// (POLYGAMMA_N_BITS, POLYGAMMA_SCALE_BITS), behind the init with polygamma_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::polygamma::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::polygamma::calculate(
            c.iterations,
            c.approx_mode != 0,
            c.fp32_dest(),
            c.polygamma_n_bits,
            c.polygamma_scale_bits,
        )
    });
}
