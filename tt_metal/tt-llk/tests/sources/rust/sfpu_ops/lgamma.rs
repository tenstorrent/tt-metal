// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::lgamma, as sfpu_operations.h dispatches it: calculate_lgamma_stirling, behind the init with
// lgamma_stirling_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::lgamma::stirling_init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::lgamma::stirling(c.iterations, c.fp32_dest()));
}
