// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::softsign, as sfpu_operations.h dispatches it: calculate_softsign, behind the init with init_softsign as
// its callback (the SFPU control write and a counter reset, then the callback).

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::softsign::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::softsign::calculate(c.approx_mode != 0, c.iterations));
}
