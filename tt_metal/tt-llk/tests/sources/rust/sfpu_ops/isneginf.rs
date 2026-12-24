// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::isneginf, as sfpu_operations.h dispatches it: _calculate_sfpu_isinf_isnan_ with the operation as its
// template argument, behind the init with no part of its own.

use sfpu::isinf_isnan::Operation;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::isinf_isnan::calculate(Operation::IsNegInf, c.iterations));
}
