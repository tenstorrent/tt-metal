// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::exponential, as sfpu_operations.h dispatches it: calculate_exponential with no scale, behind the init with
// exp_init as its callback. The approximate form that clamps negative inputs is run a face at a time over all four
// faces, whatever the variant's vector mode and iterations.

/// exp_init's exp_base_scale_factor: 1.0, as FP32 bits.
const EXP_BASE_SCALE_FACTOR: u32 = 0x3f80_0000;

/// EXP_APPROX_CLAMP_ITERATIONS: the vectors a call of the approximate clamp form covers, a face.
const EXP_APPROX_CLAMP_ITERATIONS: u32 = 8;

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::exp::init::<EXP_BASE_SCALE_FACTOR>(c.approx_mode != 0, c.clamp_negative != 0, c.fp32_dest());
}

pub fn calculate(c: &Config, dst_index: u32) {
    let approx_mode = c.approx_mode != 0;
    let clamp_negative = c.clamp_negative != 0;
    let (vector_mode, iterations) = if approx_mode && clamp_negative {
        (VectorMode::RC, EXP_APPROX_CLAMP_ITERATIONS)
    } else {
        (vector_mode(c), c.iterations)
    };
    sfpu_frame::apply(dst_index, vector_mode, || {
        sfpu::exp::calculate(iterations, approx_mode, c.fp32_dest(), clamp_negative, None)
    });
}
