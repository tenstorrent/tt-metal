// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::rdiv, as sfpu_operations.h dispatches it: calculate_rdiv with RoundingMode::None and the test's dividend,
// behind rdiv_init (the init with a callback: the SFPU control write and a counter reset, then the operation's own
// init).

/// call_unary_sfpu_operation's value, 2.0, as FP32 bits.
const VALUE: u32 = 0x4000_0000;

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::rdiv::init(c.approx_mode != 0);
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::rdiv::calculate(c.iterations, c.approx_mode != 0, c.fp32_dest(), VALUE)
    });
}
