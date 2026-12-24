// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::unary_ne, as sfpu_operations.h dispatches it on float data: calculate_unary_ne with the test's scalar,
// behind the init with no part of its own. On Int32 data the dispatcher calls calculate_comp_unary_int
// (ckernel_sfpu_comp.h) instead; the test has no launch of this operation on Int32, and that branch is not ported.

/// The scalar the tile is compared with (call_unary_sfpu_operation's `value`), 0.5, as FP32 bits.
const VALUE: u32 = 0x3f00_0000;

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::unary_comp::calculate(c.iterations, sfpu::unary_comp::Comparison::Ne, VALUE)
    });
}
