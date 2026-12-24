// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::unary_min_uint32, as sfpu_operations.h dispatches it: calculate_unary_max_min_int32 as a minimum of
// unsigned integers with the test's scalar, behind the init with unary_max_min_int32_init<false, true> as its callback.

/// The kernel's IS_MAX_OP and IS_UNSIGNED.
const IS_MAX_OP: bool = false;
const IS_UNSIGNED: bool = true;

/// call_unary_sfpu_operation's MAXMIN_SCALAR: the integer the tile is compared with.
const MAXMIN_SCALAR: u32 = 1000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::unary_max_min::init_int32(IS_MAX_OP, IS_UNSIGNED);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::unary_max_min::calculate_int32(IS_MAX_OP, IS_UNSIGNED, c.iterations, MAXMIN_SCALAR)
    });
}
