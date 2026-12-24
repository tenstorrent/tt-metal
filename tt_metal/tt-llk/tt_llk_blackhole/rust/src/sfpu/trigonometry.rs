// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Sine, cosine and tangent of a float tile (ckernel_sfpu_trigonometry.h). Of the C++ header's set these are the
//! three that reduce their argument by a multiple of pi or of pi/2.
//!
//! Each rounds `v / pi` (the tangent: `v / (pi/2)`) to an integer `j` by adding 1.5 * 2^23, which leaves the integer
//! in the sum's mantissa, takes `a = v - j * pi` in four steps (a Cody-Waite reduction: -pi as a BF16, an FP16 and
//! two FP32 parts, highest first), and evaluates a polynomial on `a`. The integer's lowest bit, shifted up to the
//! sign bit, says what to do with the result: negate it (sine, cosine), or take its negated reciprocal (tangent).
//!
//! The C++ kernels are templates on the Dst width, and the compiler numbers the LRegs of the two instances
//! differently. So each kernel here is a function generic over the same switch and over the LRegs that move, with
//! one entry point that picks the instance at run time. An entry point is not inlined: the frame calls an operation
//! from two places (the whole tile, a face at a time), and inlined there the kernel would be in the image twice.
//!
//! None of the compiled kernels has an SFPNOP. Where an instruction reads the result of the SFPMAD before it,
//! Blackhole holds it back a cycle by itself, and none of the readers it misses (SFPSWAP is one) does so here.
use super::*;
use crate::llk::kernels::math_common;

const FRAC_1_PI: u32 = 0x3ea2_f983; // 0.31830987334251404
const FRAC_2_PI: u32 = 0x3f22_f983; // 0.6366197466850281

// -pi = P0 + P1 + P2 + P3, the sine's reduction: P0 as BF16, P1 as FP16, P2 and P3 as FP32.
const NEG_PI_P0: u32 = 0xc049; // -0x1.92p+1
const NEG_PI_P1: u32 = 0x93ec; // -0x1.fbp-11
const NEG_PI_P2: u32 = 0xb528_8000; // -0x1.51p-21
const NEG_PI_P3: u32 = 0xaf05_a309; // -0x1.0b4612p-33

// -pi/2 the same way, the cosine's and the tangent's reduction.
const NEG_PI_2_P0: u32 = 0xbfc9; // -0x1.92p+0
const NEG_PI_2_P1: u32 = 0x8fec; // -0x1.fbp-12
const NEG_PI_2_P2: u32 = 0xb4a8_8000; // -0x1.51p-22
const NEG_PI_2_P3: u32 = 0xae85_a309; // -0x1.0b4612p-34

// As BF16: the bias that rounds a float to an integer in its mantissa, its negative, and the cosine's 0.5 and 2.
const ROUNDING_BIAS: u32 = 0x4b40; // 1.5 * 2^23
const NEG_ROUNDING_BIAS: u32 = 0xcb40; // -1.5 * 2^23
const HALF: u32 = 0x3f00; // 0.5
const TWO: u32 = 0x4000; // 2.0

// sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, pi/2], for a 32-bit Dst.
const SIN_FP32_C3: u32 = 0x362e_e484; // 0x1.5dc908p-19
const SIN_FP32_C2: u32 = 0xb94f_b878; // -0x1.9f70fp-13
const SIN_FP32_C1: u32 = 0x3c08_876d; // 0x1.110edap-7
const SIN_FP32_C0: u32 = 0xbe2a_aaa6; // -0x1.55554cp-3

// The same less the C3 term, for a 16-bit Dst.
const SIN_BF16_C2: u32 = 0xb945_8852; // -0x1.8b10a4p-13
const SIN_BF16_C1: u32 = 0x3c08_6151; // 0x1.10c2a2p-7
const SIN_BF16_C0: u32 = 0xbe2a_aa52; // -0x1.5554a4p-3

// tan(a) = a + a^3 (C0 + a^2 (C1 + .. + a^2 C6)) on [-pi/4, pi/4], for a 32-bit Dst.
const TAN_FP32_C6: u32 = 0x3b7d_4fc1; // 0x1.fa9f82p-9
const TAN_FP32_C5: u32 = 0x3a95_a020; // 0x1.2b404p-10
const TAN_FP32_C4: u32 = 0x3c23_c3e8; // 0x1.4787dp-7
const TAN_FP32_C3: u32 = 0x3cb1_055e; // 0x1.620abcp-6
const TAN_FP32_C2: u32 = 0x3d5d_2b8b; // 0x1.ba5716p-5
const TAN_FP32_C1: u32 = 0x3e08_8839; // 0x1.111072p-3
const TAN_FP32_C0: u32 = 0x3eaa_aaab; // 0x1.555556p-2

// The same up to the C2 term, for a 16-bit Dst.
const TAN_BF16_C2: u32 = 0x3da7_8fa7; // 0x1.4f1f4ep-4
const TAN_BF16_C1: u32 = 0x3e01_5cc0; // 0x1.02b98p-3
const TAN_BF16_C0: u32 = 0x3eaa_ca98; // 0x1.55953p-2

/// LReg `$lreg` takes the FP32 constant of bit pattern `$bits`, the way sfpi loads one that is exact in neither
/// 16-bit float format: the low half, then the high half. `sfpu::load_float` with the two words in the code stream.
macro_rules! load_fp32 {
    ($lreg:expr, $bits:expr) => {
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::UInt16, imm: $bits & 0xffff });
        tti!(SfpLoadI { lreg: $lreg, format: ImmFormat::High16, imm: $bits >> 16 });
    };
}

/// LReg `lreg`, an integer, shifted left by 31 bits in place (sfpi's `vInt <<= 31`): its lowest bit becomes the sign
/// bit, and the lanes where it was set read as negative.
const fn lowest_bit_to_sign(lreg: u32) -> SfpShft {
    SfpShft { imm: 31, src: lreg, dest: lreg, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC }
}

/// LReg `lreg` rounded to the nearest BF16 in place (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`), ahead
/// of a store to a 16-bit Dst. A float conversion does not read `b`; the compiler names the constant zero there.
const fn to_bf16_nearest(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

// Sine ----------------------------------------------------------------------------------------------------------------

/// The row counters to zero, and the constants of the sine's argument reduction: the two low parts of -pi, and 1/pi
/// (sine_init). Follows the frame's `init`.
pub fn sine_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, NEG_PI_P2);
    set_prgm_float(LREG_PRGM1, NEG_PI_P3);
    set_prgm_float(LREG_PRGM2, FRAC_1_PI);
}

/// `iterations` vectors to their sine (calculate_sine): `sin(v) = (-1)^j sin(v - j pi)` with `j = round(v / pi)`,
/// the sine on [-pi/2, pi/2] as an odd polynomial. A 16-bit Dst takes a polynomial one term shorter and the result
/// rounded to BF16.
#[inline(never)]
pub fn sine(iterations: u32, is_fp32_dest_acc_en: bool) {
    // The compiler keeps the coefficients in LReg 1 up for the whole call, and works in the three LRegs after them.
    if is_fp32_dest_acc_en {
        calculate_sine::<true, 5, 6, 7>(iterations);
    } else {
        calculate_sine::<false, 4, 5, 6>(iterations);
    }
}

/// calculate_sine for one Dst width. `Q` holds the rounded quotient's bits and then the polynomial, `V` the argument
/// and then the steps of the reduction and `a * a`, `T` is a temporary; LReg 0 holds `j`, then `a`, then the result.
fn calculate_sine<const FP32: bool, const Q: u32, const V: u32, const T: u32>(iterations: u32) {
    const C0: u32 = 1;
    const C1: u32 = 2;
    const C2: u32 = 3;
    const C3: u32 = 4;
    if FP32 {
        load_fp32!(C3, SIN_FP32_C3);
        load_fp32!(C2, SIN_FP32_C2);
        load_fp32!(C1, SIN_FP32_C1);
        load_fp32!(C0, SIN_FP32_C0);
    } else {
        load_fp32!(C2, SIN_BF16_C2);
        load_fp32!(C1, SIN_BF16_C1);
        load_fp32!(C0, SIN_BF16_C0);
    }
    for _ in 0..iterations {
        tti!(dst_load(V, 0));
        // j = v * (1 / pi) + 1.5 * 2^23: the mantissa of j is now round(v / pi), an integer.
        tti!(SfpLoadI { lreg: Q, format: ImmFormat::Bf16, imm: ROUNDING_BIAS });
        tti!(SfpMad { a: V, b: LREG_PRGM2, c: Q, dest: Q, mode: MAD_NONE });
        // q, those bits, stays in Q; j goes on in LReg 0, where the bias comes off: round(v / pi) as a float.
        tti!(SfpMov { src: Q, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: NEG_ROUNDING_BIAS, dest: 0, mode: MAD_NONE });
        // a = v + j * -pi, a part of -pi at a time. P0 and P1 are loaded here, every vector: as the C++ source notes,
        // each is one SFPLOADI in the cycle the SFPMAD after it would otherwise wait for the result before it.
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_PI_P0 });
        tti!(SfpMad { a: 0, b: T, c: V, dest: T, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: V, format: ImmFormat::Fp16, imm: NEG_PI_P1 });
        tti!(SfpMad { a: 0, b: V, c: T, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: LREG_PRGM0, c: V, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: LREG_PRGM1, c: V, dest: 0, mode: MAD_NONE });
        // q <<= 31; s = a * a; a ^= q: a negated where round(v / pi) is odd.
        tti!(lowest_bit_to_sign(Q));
        tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: V, mode: MAD_NONE });
        tti!(SfpXor { imm: 0, src: Q, dest: 0, mode: 0 });
        if FP32 {
            // r = C3 * s + C2; r = r * s + C1; c = a * s; r = r * s + C0; r = r * c + a.
            tti!(SfpMad { a: C3, b: V, c: C2, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C1, dest: Q, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: V, c: LREG_ZERO, dest: T, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C0, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: T, c: 0, dest: 0, mode: MAD_NONE });
        } else {
            // r = C2 * s + C1; c = a * s; r = r * s + C0; r = r * c + a, rounded.
            tti!(SfpMad { a: C2, b: V, c: C1, dest: Q, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: V, c: LREG_ZERO, dest: T, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C0, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: T, c: 0, dest: 0, mode: MAD_NONE });
            tti!(to_bf16_nearest(0));
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// Cosine --------------------------------------------------------------------------------------------------------------

/// The row counters to zero, and the constants of the cosine's argument reduction: the two low parts of -pi/2, and
/// 1/pi (cosine_init). Follows the frame's `init`.
pub fn cosine_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, NEG_PI_2_P2);
    set_prgm_float(LREG_PRGM1, NEG_PI_2_P3);
    set_prgm_float(LREG_PRGM2, FRAC_1_PI);
}

/// `iterations` vectors to their cosine (calculate_cosine): `cos(v) = (-1)^q sin(v - j pi/2)` with
/// `q = round(v / pi + 1/2)` and `j = 2 q - 1`, an odd number of quarter turns, and the sine polynomial of `sine`.
#[inline(never)]
pub fn cosine(iterations: u32, is_fp32_dest_acc_en: bool) {
    // The compiler keeps the coefficients in LReg 2 up for the whole call, and takes the two LRegs after them.
    if is_fp32_dest_acc_en {
        calculate_cosine::<true, 6, 7>(iterations);
    } else {
        calculate_cosine::<false, 5, 6>(iterations);
    }
}

/// calculate_cosine for one Dst width. LReg 1 holds the rounded quotient's bits and then the polynomial, `V` the
/// argument and then the steps of the reduction and `a * a`, `T` is a temporary; LReg 0 holds `j`, then `a`, then
/// the result.
fn calculate_cosine<const FP32: bool, const V: u32, const T: u32>(iterations: u32) {
    const Q: u32 = 1;
    const C0: u32 = 2;
    const C1: u32 = 3;
    const C2: u32 = 4;
    const C3: u32 = 5;
    if FP32 {
        load_fp32!(C3, SIN_FP32_C3);
        load_fp32!(C2, SIN_FP32_C2);
        load_fp32!(C1, SIN_FP32_C1);
        load_fp32!(C0, SIN_FP32_C0);
    } else {
        load_fp32!(C2, SIN_BF16_C2);
        load_fp32!(C1, SIN_BF16_C1);
        load_fp32!(C0, SIN_BF16_C0);
    }
    for _ in 0..iterations {
        tti!(dst_load(V, 0));
        // j = v * (1 / pi) + 0.5, then + 1.5 * 2^23: the mantissa of j is now round(v / pi + 0.5), an integer.
        tti!(SfpLoadI { lreg: Q, format: ImmFormat::Bf16, imm: HALF });
        tti!(SfpMad { a: V, b: LREG_PRGM2, c: Q, dest: Q, mode: MAD_NONE });
        tti!(SfpAddI { imm: ROUNDING_BIAS, dest: Q, mode: MAD_NONE });
        // q, those bits, stays in Q; j goes on in LReg 0, where the bias comes off and j becomes 2 * j - 1.
        tti!(SfpMov { src: Q, dest: 0, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: NEG_ROUNDING_BIAS, dest: 0, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: TWO });
        tti!(SfpMad { a: 0, b: T, c: LREG_NEG_ONE, dest: 0, mode: MAD_NONE });
        // a = v + j * -pi/2, a part of -pi/2 at a time, P0 and P1 loaded between the steps as in the sine.
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_PI_2_P0 });
        tti!(SfpMad { a: 0, b: T, c: V, dest: T, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: V, format: ImmFormat::Fp16, imm: NEG_PI_2_P1 });
        tti!(SfpMad { a: 0, b: V, c: T, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: LREG_PRGM0, c: V, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: LREG_PRGM1, c: V, dest: 0, mode: MAD_NONE });
        // q <<= 31; s = a * a; a ^= q: a negated where q is odd.
        tti!(lowest_bit_to_sign(Q));
        tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: V, mode: MAD_NONE });
        tti!(SfpXor { imm: 0, src: Q, dest: 0, mode: 0 });
        if FP32 {
            // r = C3 * s + C2; r = r * s + C1; c = a * s; r = r * s + C0; r = r * c + a.
            tti!(SfpMad { a: C3, b: V, c: C2, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C1, dest: Q, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: V, c: LREG_ZERO, dest: T, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C0, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: T, c: 0, dest: 0, mode: MAD_NONE });
        } else {
            // r = C2 * s + C1; c = a * s; r = r * s + C0; r = r * c + a, rounded.
            tti!(SfpMad { a: C2, b: V, c: C1, dest: Q, mode: MAD_NONE });
            tti!(SfpMul { a: 0, b: V, c: LREG_ZERO, dest: T, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: V, c: C0, dest: Q, mode: MAD_NONE });
            tti!(SfpMad { a: Q, b: T, c: 0, dest: 0, mode: MAD_NONE });
            tti!(to_bf16_nearest(0));
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// Tangent -------------------------------------------------------------------------------------------------------------

/// The row counters to zero, and the constants of the tangent's argument reduction: the two low parts of -pi/2, and
/// 2/pi (tangent_init). Follows the frame's `init`.
pub fn tangent_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, NEG_PI_2_P2);
    set_prgm_float(LREG_PRGM1, NEG_PI_2_P3);
    set_prgm_float(LREG_PRGM2, FRAC_2_PI);
}

/// `iterations` vectors to their tangent (calculate_tangent): with `j = round(v / (pi/2))` and `a = v - j pi/2`,
/// `tan(a)` where `j` is even and `-1 / tan(a)` where it is odd. A 16-bit Dst takes a shorter polynomial and the
/// result rounded to BF16.
#[inline(never)]
pub fn tangent(iterations: u32, is_fp32_dest_acc_en: bool) {
    // The compiler's LRegs for each width. sfpu_tan (`tan_fp32`, `tan_bf16`) is written for them: it takes `a` and
    // `i` where the reduction leaves them, in `J` and `I`, and goes on in `T` and `V`.
    if is_fp32_dest_acc_en {
        calculate_tangent::<true, 0, 3, 2, 1>(iterations);
    } else {
        calculate_tangent::<false, 1, 2, 0, 3>(iterations);
    }
}

/// calculate_tangent for one Dst width. `V` holds the argument and then the steps of the reduction, `I` the rounded
/// quotient's bits, `J` the quotient and then `a`, and `T` is a temporary.
fn calculate_tangent<const FP32: bool, const V: u32, const I: u32, const J: u32, const T: u32>(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(V, 0));
        // j = v * (2 / pi) + 1.5 * 2^23: the mantissa of j is now round(v / (pi/2)), an integer.
        tti!(SfpLoadI { lreg: I, format: ImmFormat::Bf16, imm: ROUNDING_BIAS });
        tti!(SfpMad { a: V, b: LREG_PRGM2, c: I, dest: I, mode: MAD_NONE });
        // i, those bits, stays in I; j goes on in J, where the bias comes off: round(v / (pi/2)) as a float.
        tti!(SfpMov { src: I, dest: J, mode: MOV_ALL_LANES });
        tti!(SfpAddI { imm: NEG_ROUNDING_BIAS, dest: J, mode: MAD_NONE });
        // i <<= 31: negative where j is odd.
        tti!(lowest_bit_to_sign(I));
        // a = v + j * -pi/2, a part of -pi/2 at a time, P0 and P1 loaded between the steps as in the sine.
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_PI_2_P0 });
        tti!(SfpMad { a: J, b: T, c: V, dest: T, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: V, format: ImmFormat::Fp16, imm: NEG_PI_2_P1 });
        tti!(SfpMad { a: J, b: V, c: T, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: J, b: LREG_PRGM0, c: V, dest: V, mode: MAD_NONE });
        tti!(SfpMad { a: J, b: LREG_PRGM1, c: V, dest: J, mode: MAD_NONE });
        if FP32 {
            tan_fp32();
            tti!(dst_store(4, 0));
        } else {
            tan_bf16();
            tti!(to_bf16_nearest(0));
            tti!(dst_store(0, 0));
        }
        tti!(NEXT_VECTOR);
    }
}

/// The tangent of the reduced argument for a 32-bit Dst, or its negated reciprocal (sfpu_tan<true>). `a` is in
/// LReg 2 and `i`, negative where the reciprocal is wanted, in LReg 3; the result is left in LReg 4. `s` is in
/// LReg 1 and `t` in LReg 0.
#[inline(always)]
fn tan_fp32() {
    // s = a * a
    tti!(SfpMul { a: 2, b: 2, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    // t = C6, then t = t * s + C for C5 down to C0, each through LReg 4.
    load_fp32!(0, TAN_FP32_C6);
    load_fp32!(4, TAN_FP32_C5);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    load_fp32!(4, TAN_FP32_C4);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    load_fp32!(4, TAN_FP32_C3);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    load_fp32!(4, TAN_FP32_C2);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    load_fp32!(4, TAN_FP32_C1);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    load_fp32!(4, TAN_FP32_C0);
    tti!(SfpMad { a: 0, b: 1, c: 4, dest: 0, mode: MAD_NONE });
    // t = t * s; r = t * a + a
    tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 2, c: 2, dest: 4, mode: MAD_NONE });
    // v_if (i < 0)
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_LT0 });
    // s = -1.0 * r + a; s = t * a + s: what the rounding of r lost. The first is an SFPADD, whose first operand the
    // compiler fills with LReg 10, 1.0, and negates.
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 2, dest: 1, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: 0, b: 2, c: 1, dest: 1, mode: MAD_NONE });
    // t = approx_recip(r); e = -r * t + 1.0, in the LReg a leaves; t = -t * e - t: one Newton-Raphson step to -1 / r.
    tti!(SfpARecip { src: 4, dest: 0, mode: RecipMode::Recip });
    tti!(SfpMad { a: 4, b: 0, c: LREG_ONE, dest: 2, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: 0, b: 2, c: 0, dest: 0, mode: MAD_NEGATE_A | MAD_NEGATE_C });
    // r = r * t + 1.0; r = s * t + r; r = r * t + t
    tti!(SfpMad { a: 4, b: 0, c: LREG_ONE, dest: 4, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 0, c: 4, dest: 4, mode: MAD_NONE });
    tti!(SfpMad { a: 4, b: 0, c: 0, dest: 4, mode: MAD_NONE });
    // v_endif
    tti!(ALL_LANES);
}

/// The tangent of the reduced argument for a 16-bit Dst, or its negated reciprocal (sfpu_tan<false>). `a` is in
/// LReg 0 and `i`, negative where the reciprocal is wanted, in LReg 2; the result replaces `a`. `s` is in LReg 3 and
/// `t` in LReg 1.
#[inline(always)]
fn tan_bf16() {
    // s = a * a
    tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
    // t = C2, then t = t * s + C for C1 and C0, each through LReg 4.
    load_fp32!(1, TAN_BF16_C2);
    load_fp32!(4, TAN_BF16_C1);
    tti!(SfpMad { a: 1, b: 3, c: 4, dest: 1, mode: MAD_NONE });
    load_fp32!(4, TAN_BF16_C0);
    tti!(SfpMad { a: 1, b: 3, c: 4, dest: 1, mode: MAD_NONE });
    // t = t * s; r = t * a + a
    tti!(SfpMul { a: 1, b: 3, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
    tti!(SfpMad { a: 1, b: 0, c: 0, dest: 0, mode: MAD_NONE });
    // v_if (i < 0)
    tti!(SfpSetCc { imm: 0, src: 2, dest: 0, mode: SETCC_LT0 });
    // t = approx_recip(r); e = -r * t + 1.0, in the LReg i leaves; r = -t * e - t: one Newton-Raphson step to -1 / r.
    tti!(SfpARecip { src: 0, dest: 1, mode: RecipMode::Recip });
    tti!(SfpMad { a: 0, b: 1, c: LREG_ONE, dest: 2, mode: MAD_NEGATE_A });
    tti!(SfpMad { a: 1, b: 2, c: 1, dest: 0, mode: MAD_NEGATE_A | MAD_NEGATE_C });
    // v_endif
    tti!(ALL_LANES);
}
