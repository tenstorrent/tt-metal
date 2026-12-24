// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::right_shift, as sfpu_operations.h dispatches it: calculate_right_shift on DataFormat::Int32 with the
// variant's shift amount (SHIFT_AMOUNT), behind the init with no part of its own.

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::unary_shift::right_shift(c.iterations, c.shift_amount));
}
