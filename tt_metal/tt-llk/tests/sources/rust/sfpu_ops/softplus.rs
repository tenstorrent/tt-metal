// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::softplus, as sfpu_operations.h dispatches it: calculate_softplus with the variant's beta, 1 / beta and
// threshold (SOFTPLUS_TEST_BETA, SOFTPLUS_TEST_BETA_RECIP and SOFTPLUS_TEST_THRESHOLD, FP32 bit patterns), behind the
// init with no callback, which is the SFPU control write and then softplus_init.

pub fn init(_c: &Config) {
    sfpu_frame::init_once();
    sfpu::softplus::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || {
        sfpu::softplus::calculate(
            c.iterations,
            c.fp32_dest(),
            c.softplus_beta,
            c.softplus_beta_recip,
            c.softplus_threshold,
        )
    });
}
