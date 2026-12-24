// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Hardmish of a float tile, `x * clamp(x / 2 + 1, 0, 1)`: 0 at and below -2, `x` from 0 up, and `x (x + 2) / 2`
//! between (ckernel_sfpu_hardmish.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;
use crate::llk::helpers::defs::format;

/// 0.5, as SFPLOADI's BF16 immediate.
const HALF: u32 = 0x3f00;

/// LReg `$r`, an FP32 result, as the store to Dst needs it (round_to_dest of ckernel_sfpu_conversions.h): rounded to
/// the nearest BF16, ties away from zero, when Dst is 16 bits wide and its format, `$dest_16bit_format`, is
/// `format::FLOAT16_B`. A 32-bit Dst and an FP16 one take the value as it is.
macro_rules! round_to_dest {
    ($r:expr, $is_fp32_dest_acc_en:expr, $dest_16bit_format:expr) => {
        if !$is_fp32_dest_acc_en && $dest_16bit_format == format::FLOAT16_B {
            // The float conversions take no second operand: the compiler fills `b` with LReg 9.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: $r,
                dest: $r,
                mode: STOCH_FP32_TO_BF16
            });
        }
    };
}

/// `iterations` vectors to `x * clamp(0.5 x + 1, 0, 1)` (hardmish). `dest_16bit_format` is the format of Dst when
/// Dst is 16 bits wide (the C++ kernel's `DEST_16BIT_FORMAT`): the product is rounded for a BF16 Dst, before the
/// store truncates it.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, dest_16bit_format: u32) {
    for _ in 0..iterations {
        // LReg 1 = x.
        tti!(dst_load(1, 0));
        // LReg 0 = scale = 0.5 x + 1.
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: HALF });
        tti!(SfpMad { a: 1, b: 0, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        // SFPMAD's result is not there for the instruction right after it.
        tti!(SfpNop);
        // The maximum with zero, then the minimum with one (SFPSWAP: `b` takes the minimum, `a` the maximum; a
        // constant LReg is not written).
        tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: LREG_ONE, b: 0, mode: SWAP_MIN_MAX });
        // LReg 1 = x * scale. No SFPNOP follows: the compiler puts none before the rounding or the store.
        tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        round_to_dest!(1, is_fp32_dest_acc_en, dest_16bit_format);
        tti!(dst_store(1, 0));
        tti!(NEXT_VECTOR);
    }
}
