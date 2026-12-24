// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::left_shift, as sfpu_operations.h dispatches it: calculate_left_shift on DataFormat::Int32 with the
// variant's shift amount (SHIFT_AMOUNT), behind the init with no part of its own.

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::unary_shift::left_shift(c.iterations, c.shift_amount));
}
