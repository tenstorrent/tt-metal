// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::sign, as sfpu_operations.h dispatches it: calculate_sign, behind the init with no part of its own. The
// kernel does not read the argument the dispatcher passes it (exponent_size_8, 0), so the Rust one takes none.

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::sign::calculate(c.iterations));
}
