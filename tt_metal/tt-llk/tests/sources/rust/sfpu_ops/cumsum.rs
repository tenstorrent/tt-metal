// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::cumsum, as sfpu_operations.h dispatches it: calculate_cumsum, or with SFPU_CUMSUM_COMPENSATED
// calculate_cumsum_compensated, one column scan of the whole tile (VectorMode::RC_custom), behind the init with
// cumsum_init or cumsum_compensated_init as its callback.

pub fn init(c: &Config) {
    sfpu_frame::init();
    if c.cumsum_compensated != 0 {
        sfpu::cumsum::compensated_init();
    } else {
        sfpu::cumsum::init();
    }
}

pub fn calculate(c: &Config, dst_index: u32) {
    // With SFPU_SCAN_CHAIN the tiles of a Dst section form one chain: only the section's first tile restarts the
    // running sums and the compensation (call_unary_sfpu_operation's `first`).
    let first = c.scan_chain == 0 || dst_index == 0;
    if c.cumsum_compensated != 0 {
        sfpu_frame::apply(dst_index, VectorMode::RcCustom, || {
            sfpu::cumsum::calculate_compensated(first, c.fp32_dest())
        });
    } else {
        sfpu_frame::apply(dst_index, VectorMode::RcCustom, || sfpu::cumsum::calculate(first));
    }
}
