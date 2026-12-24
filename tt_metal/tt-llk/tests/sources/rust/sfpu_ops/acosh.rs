// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::acosh, as sfpu_operations.h dispatches it: calculate_acosh, behind the init with init_inverse_hyperbolic
// as its callback. The kernel does not read its APPROXIMATION_MODE, so the Rust one takes none.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::inverse_hyperbolic::init(c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::inverse_hyperbolic::acosh(c.iterations, c.fp32_dest()));
}
