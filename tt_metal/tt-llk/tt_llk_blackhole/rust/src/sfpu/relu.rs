// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The ReLU family on a float tile, and relu_min on an integer tile as well (ckernel_sfpu_relu.h). Their init is the
//! frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors through the leaky ReLU: every value below zero is multiplied by `slope`, an FP32 bit pattern
/// (_calculate_lrelu_).
///
/// The slope is loaded the way the C++ kernel loads one it is given at run time: the low half and then the high half,
/// whatever the value. The test passes a literal, 0.1, which the compiler loads the same way. What it makes of other
/// literals is not followed (one exact as BF16 becomes SFPMULI's immediate, 1.0 drops the multiply).
pub fn lrelu(iterations: u32, slope: u32) {
    push(SfpLoadI { lreg: 1, format: ImmFormat::UInt16, imm: slope & 0xffff });
    push(SfpLoadI { lreg: 1, format: ImmFormat::High16, imm: slope >> 16 });
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The lanes where zero is above the value: SFPGT compares `dest` with `src`.
        tti!(SfpGt { imm: 0, src: 0, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        // No SFPNOP: the SFPENCC stands between the multiply and the store that reads its result.
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors clamped to `[0, threshold]`, an FP32 bit pattern (_relu_max_ on floats): the minimum with
/// the threshold, then the maximum with zero.
pub fn relu_max(iterations: u32, threshold: u32) {
    set_prgm_float(LREG_PRGM1, threshold);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // SFPSWAP's `b` (the hardware's VD) takes the minimum and `a` (VC) the maximum; a constant LReg is not written.
        tti!(SfpSwap { a: LREG_PRGM1, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// In `iterations` vectors, every value below `threshold`, an FP32 bit pattern, becomes the threshold (_relu_min_
/// on floats).
pub fn relu_min(iterations: u32, threshold: u32) {
    load_float(0, threshold);
    for _ in 0..iterations {
        tti!(dst_load(1, 0));
        tti!(SfpGt { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
        tti!(dst_store(0, 0));
        tti!(ALL_LANES);
        tti!(NEXT_VECTOR);
    }
}

/// The vector at the row counter to LReg 0 and back as two's-complement integers, whatever format the thread reads
/// Dst in (sfpi's `dst_reg[0].mode<INT_DEST_LAYOUT>()`, which is `DataLayout::I32`).
const INT_DST_LOAD: SfpLoad = SfpLoad { format: SfpFormat::Int32, ..dst_load(0, 0) };
const INT_DST_STORE: SfpStore = SfpStore { format: SfpFormat::Int32, ..dst_store(0, 0) };

/// The lanes where LReg 0 is negative (sfpi's `v_if(a < 0)`).
const NEGATIVE_LANES: SfpSetCc = SfpSetCc { imm: 0, src: 0, dest: 0, mode: SETCC_LT0 };

/// Of the lanes enabled, those where LReg 0 is below `threshold`, which LReg 1 holds (sfpi's `v_if(a < threshold)`):
/// the lanes where the difference, in LReg 2, is negative. The C++ compiler knows the threshold, and adds its negation
/// as SFPIADD's 12-bit signed immediate where that fits; where it does not, it subtracts a copy of LReg 1.
#[inline(always)]
fn lanes_below(threshold: i32) {
    if -2047 <= threshold && threshold <= 2048 {
        push(SfpIAdd { imm: threshold.wrapping_neg() as u32 & 0xfff, src: 0, dest: 2, mode: IADD_IMM });
    } else {
        // The copy is made in every lane, enabled or not; SFPIADD then takes LReg 0 minus LReg 2 into LReg 2.
        tti!(SfpMov { src: 1, dest: 2, mode: MOV_ALL_LANES });
        tti!(SfpIAdd { imm: 0, src: 0, dest: 2, mode: IADD_SUB });
    }
}

/// In `iterations` vectors of two's-complement integers, every value below `threshold` becomes the threshold
/// (_relu_min_ on integers, with INT_DEST_LAYOUT).
///
/// The integer compare is a subtract, which gives the wrong answer once its operands are 2^31 or more apart. So the
/// C++ kernel has a loop for each sign of the threshold (ThresholdSign), and each leaves the subtract operands of one
/// sign only.
///
/// The threshold is a constant to the C++ compiler, and this issues what the compiler makes of each value. Two cases
/// are not followed: a threshold whose bits are exact as FP16 (see `load_int`), and the three non-zero thresholds
/// whose bits a constant LReg holds as a float (1.0, -1.0 and 0.8373). The compiled kernel reads those three in place
/// and keeps the difference in LReg 1; here they are copied to LReg 1.
pub fn relu_min_int(iterations: u32, threshold: u32) {
    let signed = threshold as i32;
    if signed < 0 {
        load_int(1, threshold);
        for _ in 0..iterations {
            tti!(INT_DST_LOAD);
            // Only a negative value can be below a negative threshold. The inner `v_if` narrows the outer one's
            // lanes, with nothing pushed on the flag stack: the two end together.
            tti!(NEGATIVE_LANES);
            lanes_below(signed);
            tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
            tti!(ALL_LANES);
            tti!(INT_DST_STORE);
            tti!(NEXT_VECTOR);
        }
    } else if signed == 0 {
        // The sign test is the whole compare. Nothing is loaded: the zero is read from its constant LReg.
        for _ in 0..iterations {
            tti!(INT_DST_LOAD);
            tti!(NEGATIVE_LANES);
            tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
            tti!(ALL_LANES);
            tti!(INT_DST_STORE);
            tti!(NEXT_VECTOR);
        }
    } else {
        load_int(1, threshold);
        for _ in 0..iterations {
            tti!(INT_DST_LOAD);
            // The negative values take the threshold first, which is their answer and leaves the compare none.
            tti!(NEGATIVE_LANES);
            tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
            tti!(ALL_LANES);
            lanes_below(signed);
            tti!(SfpMov { src: 1, dest: 0, mode: MOV_NONE });
            tti!(ALL_LANES);
            tti!(INT_DST_STORE);
            tti!(NEXT_VECTOR);
        }
    }
}
