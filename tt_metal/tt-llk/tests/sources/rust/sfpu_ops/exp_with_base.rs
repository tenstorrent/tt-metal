// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::exp_with_base, as sfpu_operations.h dispatches it: calculate_exponential_const_scale, which is
// calculate_exponential with the test's scale, behind the init with exp_init as its callback. The accurate forms take
// the scale in the call and the approximate forms from the init. The approximate form that clamps negative inputs is
// run a face at a time over all four faces, whatever the variant's vector mode and iterations.

/// EXP_WITH_BASE_SCALE_BF16: the scale, 0.5 (the base is e^0.5), as BF16 bits for the call, and
/// EXP_WITH_BASE_SCALE_FP32: the same as FP32 bits for the init.
const EXP_WITH_BASE_SCALE_BF16: u32 = 0x3f00;
const EXP_WITH_BASE_SCALE_FP32: u32 = EXP_WITH_BASE_SCALE_BF16 << 16;

/// EXP_APPROX_CLAMP_ITERATIONS: the vectors a call of the approximate clamp form covers, a face.
const EXP_APPROX_CLAMP_ITERATIONS: u32 = 8;

pub fn init(c: &Config) {
    sfpu_frame::init();
    sfpu::exp::init::<EXP_WITH_BASE_SCALE_FP32>(c.approx_mode != 0, c.clamp_negative != 0, c.fp32_dest());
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
        sfpu::exp::calculate(iterations, approx_mode, c.fp32_dest(), clamp_negative, Some(EXP_WITH_BASE_SCALE_BF16))
    });
}
