// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::log_with_base, as sfpu_operations.h dispatches it: calculate_log with base scaling on its exact base-two
// path, behind the init with log_init as its callback.

/// calculate_log's HAS_BASE_SCALING and IS_BASE_TWO.
const HAS_BASE_SCALING: bool = true;
const IS_BASE_TWO: bool = true;
/// call_unary_sfpu_operation's log_base_scale_factor: 1/ln(2) as FP32 bits, for log2(x).
const LOG_BASE_SCALE_FACTOR: u32 = 0x3fb8_aa3b;

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::log::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::log::calculate(c.iterations, HAS_BASE_SCALING, c.fp32_dest(), IS_BASE_TWO, LOG_BASE_SCALE_FACTOR)
    });
}
