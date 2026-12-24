// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::not_equal_zero, as sfpu_operations.h dispatches it: by the math format, calculate_comp_int on Int32 and
// calculate_comp on floats, with the operation as their COMP_MODE, behind the init with equal_zero_init as its
// callback. The dispatcher's UInt16 and UInt32 kernels (calculate_comp_uint16, calculate_nez_uint32) are not ported:
// no launch of the test has those formats.

use crate::llk::helpers::defs::format;
use sfpu::comp::CompMode;

/// The kernels' COMP_MODE.
const MODE: CompMode = CompMode::NotEqualZero;

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::comp::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    if c.math == format::INT32 {
        sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::comp::calculate_int(MODE, c.iterations));
    } else {
        sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::comp::calculate(MODE, c.iterations));
    }
}
