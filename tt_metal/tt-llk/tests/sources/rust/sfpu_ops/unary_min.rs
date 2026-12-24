// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::unary_min, as sfpu_operations.h dispatches it: calculate_unary_max_min as a minimum with the test's scalar,
// behind the init with unary_max_min_init<false> as its callback.

/// unary_max_min_init's IS_MAX_OP.
const IS_MAX_OP: bool = false;

/// The scalar the tile is compared with, 0.0, as FP32 bits.
const VALUE: u32 = 0;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::unary_max_min::init(IS_MAX_OP);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::unary_max_min::calculate(c.iterations, VALUE));
}
