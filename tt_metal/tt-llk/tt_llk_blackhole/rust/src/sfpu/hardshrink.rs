// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Hardshrink of a float tile: values within λ of zero become zero (ckernel_sfpu_hardshrink.h,
//! ckernel_sfpu_hardshrink_bf16.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

/// The λ the whole-tile BF16 form below is fitted for, 0.5, as FP32 bits (hardshrink_bf16_param0_bits).
const BF16_LAMBDA: u32 = 0x3f00_0000;

/// Whether the SFPU reads Dst as BF16 (bf16_dest_hardshrink): the formats the whole-tile BF16 form is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// In `iterations` vectors, every value with `|x| <= lambda`, an FP32 bit pattern, becomes zero
/// (calculate_hardshrink).
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, lambda: u32) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() && lambda == BF16_LAMBDA {
        calculate_bf16_tile();
        return;
    }
    load_float(1, lambda);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The magnitude, the sign bit cleared, in place of the value: only the lanes to zero are stored.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 0, mode: SETSGN_IMM });
        tti!(SfpLe { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
        tti!(dst_store(LREG_ZERO, 0));
        tti!(ALL_LANES);
        tti!(NEXT_VECTOR);
    }
}

/// A whole BF16 tile with λ = 0.5 (calculate_hardshrink_bf16): the C++ kernel's instructions in its stall-filling
/// order. The vectors go in pairs through LReg 0 and 1, their magnitudes through LReg 2 and 3, each addressed by
/// its offset from the row counter, which stays; λ is in LReg 7.
#[inline(never)]
fn calculate_bf16_tile() {
    // λ in two halves, the first vector's load between them.
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::High16, imm: BF16_LAMBDA >> 16 });
    tti!(dst_load(0, 0));
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::Low16, imm: BF16_LAMBDA & 0xffff });
    // The first pair, one vector after the other.
    tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
    tti!(SfpLe { imm: 0, src: 7, dest: 2, mode: SFPCMP_SET_CC });
    tti!(dst_store(LREG_ZERO, 0));
    tti!(ALL_LANES);
    tti!(dst_load(1, 1));
    tti!(SfpSetSgn { imm: 0, src: 1, dest: 3, mode: SETSGN_IMM });
    tti!(SfpLe { imm: 0, src: 7, dest: 3, mode: SFPCMP_SET_CC });
    tti!(dst_store(LREG_ZERO, 1));
    tti!(ALL_LANES);
    // The other fifteen: both loads and magnitudes, then the two compares and stores.
    for pair in 1..16 {
        let (first, second) = (2 * pair, 2 * pair + 1);
        push(dst_load(0, first));
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
        push(dst_load(1, second));
        tti!(SfpSetSgn { imm: 0, src: 1, dest: 3, mode: SETSGN_IMM });
        tti!(SfpLe { imm: 0, src: 7, dest: 2, mode: SFPCMP_SET_CC });
        push(dst_store(LREG_ZERO, first));
        tti!(ALL_LANES);
        tti!(SfpLe { imm: 0, src: 7, dest: 3, mode: SFPCMP_SET_CC });
        push(dst_store(LREG_ZERO, second));
        tti!(ALL_LANES);
    }
}
