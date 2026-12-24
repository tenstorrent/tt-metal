// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::erfc, as sfpu_operations.h dispatches it: calculate_erfc behind erfc_init (the init with a callback: the
// SFPU control write and a counter reset, then the operation's own init).

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::erfc::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::erfc::calculate(c.iterations, c.fp32_dest()));
}
