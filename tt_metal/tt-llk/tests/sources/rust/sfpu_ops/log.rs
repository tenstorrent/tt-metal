// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::log, as sfpu_operations.h dispatches it: calculate_log with no base scaling, behind the init with
// log_init as its callback.

/// calculate_log's HAS_BASE_SCALING, and its IS_BASE_TWO at the template's default.
const HAS_BASE_SCALING: bool = false;
const IS_BASE_TWO: bool = false;
/// call_unary_sfpu_operation's log_base_scale_factor, which the kernel does not read without base scaling.
const LOG_BASE_SCALE_FACTOR: u32 = 0;

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::log::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::log::calculate(c.iterations, HAS_BASE_SCALING, c.fp32_dest(), IS_BASE_TWO, LOG_BASE_SCALE_FACTOR)
    });
}
