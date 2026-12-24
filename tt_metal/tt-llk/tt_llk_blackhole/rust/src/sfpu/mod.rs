// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The operations the math thread runs on the SFPU (the C++ LLK's sfpu kernels, `ckernel_sfpu_*.h`), each under its
//! C++ header's name less the `ckernel_sfpu_`.
//!
//! An operation works on the tile the Dst row counter points at (`kernels::math_eltwise_unary_sfpu::apply` sets
//! that up), a vector at a time. A vector is four Dst rows at every second column, so a 32x32 tile is 32 vectors and
//! the row counter moves two rows from one vector to the next. `iterations` is the number of vectors a call covers.
//!
//! The C++ kernels are sfpi code, and the instructions a call issues are the compiler's choice. Each operation here
//! issues the instructions its compiled C++ kernel executes, in the same order. Where the C++ kernel shortens a
//! repeated stretch with a replay record (the compiler's, or its own) these issue the stretch again. None of them
//! writes the replay buffer, so none needs what a record needs in a build with instruction gathering on: gathering
//! switched off around it.
use crate::llk::helpers::addr_mod::ADDR_MOD_HOLD;
use crate::llk::helpers::hw::push;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;

pub mod abs;
pub mod activations;
pub mod add1;
pub mod cast_fp32_to_fp16a;
pub mod cbrt;
pub mod celu;
pub mod clamp;
pub mod comp;
pub mod cumprod;
pub mod cumsum;
pub mod digamma;
pub mod elu;
pub mod erf;
pub mod erfc;
pub mod erfinv;
pub mod exp;
pub mod exp2;
pub mod expm1;
pub mod expm1_cw;
pub mod fill;
pub mod fmod;
pub mod gelu;
pub mod gelu_tanh;
pub mod hardmish;
pub mod hardshrink;
pub mod hardtanh;
pub mod heaviside;
pub mod hyperbolic;
pub mod i0;
pub mod i1;
pub mod identity;
pub mod inverse_hyperbolic;
pub mod inverse_trigonometry;
pub mod isinf_isnan;
pub mod lgamma;
pub mod log;
pub mod log1p;
pub mod logical_not;
pub mod mish;
pub mod negative;
pub mod prelu;
pub mod quick_gelu;
pub mod rand;
pub mod rdiv;
pub mod recip;
pub mod relu;
pub mod remainder;
pub mod rounding_ops;
pub mod rpow;
pub mod rsqrt;
pub mod selu;
pub mod sigmoid;
pub mod sigmoid_appx;
pub mod sign;
pub mod signbit;
pub mod silu;
pub mod softplus;
pub mod softshrink;
pub mod softsign;
pub mod sqrt;
pub mod sqrt_custom;
pub mod square;
pub mod tanh;
pub mod tanh_derivative;
pub mod tanhshrink;
pub mod threshold;
pub mod trigonometry;
pub mod unary_comp;
pub mod unary_max_min;
pub mod unary_power;
pub mod unary_shift;
pub mod xielu;

/// LReg `lreg` takes vector `index` past the row counter (sfpi's `dst_reg[index]`), converted from the format the
/// thread is configured to read Dst in (`SfpFormat::SrcB`: FP32 when the SFPU is set to a 32-bit Dst, else FP16 or
/// BF16 as the SrcB format says); the counter stays.
pub const fn dst_load(lreg: u32, index: u32) -> SfpLoad {
    SfpLoad { lreg, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * index }
}

/// Vector `index` past the row counter takes LReg `lreg`, in the lanes enabled.
pub const fn dst_store(lreg: u32, index: u32) -> SfpStore {
    SfpStore { lreg, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * index }
}

/// The row counter to the next vector (sfpi's `dst_reg++`).
pub const NEXT_VECTOR: IncRwc = IncRwc { cr: 0, d: 2, b: 0, a: 0 };

/// All lanes active again after a compare (sfpi's `v_endif`): the lane flags stay in use, and every flag is set.
pub const ALL_LANES: SfpEnCc =
    SfpEnCc { imm: ENCC_ENABLE | ENCC_FLAGS, dest: 0, mode: ENCC_SET_ENABLE | ENCC_SET_FLAGS };

/// LReg `lreg` takes the FP32 value of bit pattern `bits` in every lane, the way sfpi loads a constant into a
/// general LReg: a copy of the constant LReg that holds the value if one does, one SFPLOADI when the low half is zero
/// (the value is exact as BF16), else the low half and then the high half.
///
/// Two of sfpi's forms are not followed: it loads a value exact as FP16 in one SFPLOADI (two here), and a compiled
/// kernel reads a constant LReg in place where it can instead of copying it (an operation here keeps its LRegs).
#[inline(always)]
pub fn load_float(lreg: u32, bits: u32) {
    if let Some(constant) = const_lreg(bits) {
        push(SfpMov { src: constant, dest: lreg, mode: MOV_ALL_LANES });
    } else if bits & 0xffff == 0 {
        push(SfpLoadI { lreg, format: ImmFormat::Bf16, imm: bits >> 16 });
    } else {
        push(SfpLoadI { lreg, format: ImmFormat::UInt16, imm: bits & 0xffff });
        push(SfpLoadI { lreg, format: ImmFormat::High16, imm: bits >> 16 });
    }
}

/// Programmable constant `prgm` (`LREG_PRGM0` to `2`) takes the FP32 value of bit pattern `bits`. LReg 0 is used
/// on the way.
#[inline(always)]
pub fn set_prgm_float(prgm: u32, bits: u32) {
    load_float(0, bits);
    push(SfpConfig { imm: 0, dest: prgm, mode: CONFIG_FROM_LREG0 });
}

/// Programmable constant `prgm` takes the integer `value`, which must fit 16 bits. LReg 0 is used on the way.
#[inline(always)]
pub fn set_prgm_uint16(prgm: u32, value: u32) {
    push(SfpLoadI { lreg: 0, format: ImmFormat::UInt16, imm: value & 0xffff });
    push(SfpConfig { imm: 0, dest: prgm, mode: CONFIG_FROM_LREG0 });
}

/// LReg `lreg` takes the integer `value` (two's complement, as 32 bits) in every lane, the way sfpi loads an integer
/// constant into a general LReg: one SFPLOADI when the value is not zero and fits 16 bits, unsigned or sign-extended.
/// The rest sfpi loads by the 32-bit pattern, as it does a float (`load_float`): zero is a copy of its constant LReg,
/// a value whose low half is zero is one SFPLOADI of the high half (the BF16 form), and anything else is the low
/// half and then the high half.
///
/// With `load_float`, this does not follow sfpi's one SFPLOADI for a pattern exact as FP16 (two here).
#[inline(always)]
pub fn load_int(lreg: u32, value: u32) {
    if value != 0 && value <= 0xffff {
        push(SfpLoadI { lreg, format: ImmFormat::UInt16, imm: value });
    } else if value >= 0xffff_8000 {
        push(SfpLoadI { lreg, format: ImmFormat::Int16, imm: value & 0xffff });
    } else {
        load_float(lreg, value);
    }
}

/// LReg `$lreg` takes the 32-bit pattern `$bits` in every lane, from the code stream: the low half, then the high
/// half. This is sfpi's load of a constant that no single SFPLOADI gives (`load_float`'s last form), for a pattern
/// known at compile time.
macro_rules! load_bits {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}
pub(crate) use load_bits;

/// The two instructions that give LReg `lreg` the FP32 constant of bit pattern `bits` when it is exact in neither
/// 16-bit float format, for `tti!`: `load_low`, its low half as an integer, then `load_high`, its high half over
/// that (`load_float`'s third form, with the LReg and the value known at compile time).
pub const fn load_low(lreg: u32, bits: u32) -> SfpLoadI {
    SfpLoadI { lreg, format: ImmFormat::UInt16, imm: bits & 0xffff }
}

pub const fn load_high(lreg: u32, bits: u32) -> SfpLoadI {
    SfpLoadI { lreg, format: ImmFormat::High16, imm: bits >> 16 }
}

/// A signed value as the 12-bit immediate of an SFPU instruction (SFPIADD's addend, SFPSHFT's amount).
pub const fn imm12(value: i32) -> u32 {
    (value as u32) & 0xfff
}

/// LReg `dest` takes LReg `src` rounded to the nearest BF16 (sfpi's `convert<vFloat16b>(v, RoundMode::Nearest)`): a
/// store to a 16-bit Dst truncates, so a kernel that wants its result rounded does it first.
pub const fn nearest_bf16(src: u32, dest: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src, dest, mode: STOCH_FP32_TO_BF16 }
}
