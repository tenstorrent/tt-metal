// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::round, as sfpu_operations.h dispatches it: _calculate_round_ with no decimal places, behind the init with
// no part of its own.

/// call_unary_sfpu_operation's `decimals` argument to _calculate_round_: round to whole numbers.
const DECIMALS: i32 = 0;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::rounding_ops::round(c.iterations, DECIMALS));
}
