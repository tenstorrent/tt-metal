// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::square, as sfpu_operations.h dispatches it: calculate_square behind square_init (the init with a callback:
// the SFPU control write, then the operation's own init).

pub fn init(_c: &Config) {
    sfpu_frame::init_once();
    sfpu::square::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::square::calculate(c.iterations, c.fp32_dest()));
}
