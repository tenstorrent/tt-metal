// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::digamma, as sfpu_operations.h dispatches it: calculate_digamma, behind the init with digamma_init as
// its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::digamma::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::digamma::calculate(c.iterations));
}
