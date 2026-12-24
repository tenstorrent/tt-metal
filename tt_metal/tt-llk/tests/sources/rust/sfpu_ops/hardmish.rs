// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::hardmish, as sfpu_operations.h dispatches it: hardmish with the 16-bit Dst format the math format names,
// behind the init with no part of its own.

use crate::llk::helpers::defs::format;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    // hardmish's DEST_16BIT_FORMAT: DataFormat::Float16 when that is the math format, DataFormat::Float16_b for any
    // other.
    let dest_16bit_format = if c.math == format::FLOAT16 { format::FLOAT16 } else { format::FLOAT16_B };
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::hardmish::calculate(c.iterations, c.fp32_dest(), dest_16bit_format)
    });
}
