// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::rand, as sfpu_operations.h dispatches it: rand on each of the tile's four faces (VectorMode::RC, whatever
// the variant's vector mode) with the variant's interval (RAND_FROM_BITS, RAND_SCALE_BITS), behind the init under
// SfpuType::unused with rand_init as its callback, which seeds the PRNG with the variant's RAND_SEED.

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::rand::init(c.rand_seed);
}

pub fn calculate(c: &Config, dst_index: u32) {
    // rand stores FP32 draws and needs a 32-bit Dst (a static_assert in the C++ dispatcher).
    llk_assert!(c.fp32_dest());
    sfpu_frame::apply(dst_index, VectorMode::RC, || sfpu::rand::rand(c.rand_from_bits, c.rand_scale_bits));
}
