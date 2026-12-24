// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::cumprod, as sfpu_operations.h dispatches it: calculate_cumprod, one column scan of the whole tile
// (VectorMode::RC_custom), behind the init with cumprod_init as its callback.

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::cumprod::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    // With SFPU_SCAN_CHAIN the tiles of a Dst section form one chain: only the section's first tile restarts the
    // running products (call_unary_sfpu_operation's `first`).
    let first = c.scan_chain == 0 || dst_index == 0;
    sfpu_frame::apply(dst_index, VectorMode::RcCustom, || sfpu::cumprod::calculate(first));
}
