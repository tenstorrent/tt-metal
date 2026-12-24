// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::signbit, as sfpu_operations.h dispatches it: calculate_signbit behind signbit_init, or, when the math
// format is Int32, calculate_signbit_int32 behind signbit_int32_init (the init with a callback: the SFPU control write
// and a counter reset, then the operation's own init).

use crate::llk::helpers::defs::format;

pub fn init(c: &Config) {
    sfpu_frame::init();
    if c.math == format::INT32 {
        sfpu::signbit::init_int32();
    } else {
        sfpu::signbit::init();
    }
}

pub fn calculate(c: &Config, dst_index: u32) {
    if c.math == format::INT32 {
        sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::signbit::calculate_int32(c.iterations));
    } else {
        sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::signbit::calculate(c.iterations));
    }
}
