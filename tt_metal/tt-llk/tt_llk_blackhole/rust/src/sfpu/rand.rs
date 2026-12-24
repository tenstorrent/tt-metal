// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Uniform random numbers into a face of a float tile (ckernel_sfpu_rand.h): every value becomes a draw from
//! `[from, from + scale]`, whatever Dst held.
//!
//! The bits come from the hardware PRNG, a generator per lane, all of them seeded alike. A draw is 32 bits of it plus
//! a salt of the lane, passed through a bijective 32-bit mixer; the low 31 bits of that, as a float, times
//! `scale / 2^31`, plus `from`.
//!
//! The C++ kernel is written in instructions (`TTI_`), not in sfpi, so what it issues is what its source reads. It
//! records the instructions of one vector in the replay buffer and plays them for the other seven of the face;
//! here they are issued eight times.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::helpers::cfg::defs::PRNG_SEED_Seed_Val;
use crate::llk::helpers::hw::cfg_wr;
use crate::llk::kernels::math_common;

// The LRegs that hold a value for the whole call: the interval's width and start, and the lanes' salt. Of the others,
// LReg 0 holds the PRNG's bits, LReg 4 and 5 are the mixer's, and LReg 6 takes the draw.
const SCALE: u32 = 1;
const FROM: u32 = 2;
const SALT: u32 = 3;

/// The vectors of a face.
const FACE_VECTORS: u32 = 8;

const ONE_OVER_2_POW_31: u32 = 0x3000; // 2^-31, as BF16

/// LReg `dest` takes LReg `src` shifted by `bits`: to the left, or when negative to the right, zeros coming in.
const fn shift(bits: i32, src: u32, dest: u32) -> SfpShft {
    SfpShft { imm: (bits as u32) & 0xfff, src, dest, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC }
}

/// LReg `dest` takes the next 32 bits of each lane's PRNG (rand_prng).
const fn rand_prng(dest: u32) -> SfpMov {
    SfpMov { src: MOV_SPECIAL_PRNG, dest, mode: MOV_FROM_SPECIAL }
}

/// The row counters to zero, and the PRNG seeded with `seed` (rand_init). Follows the frame's `init`.
pub fn init(seed: u32) {
    math_common::reset_counters();
    // All ones is the state the hardware's generator, an XNOR LFSR, never leaves.
    let seed = if seed == 0xffff_ffff { 0xffff_fffe } else { seed };
    init_prng_seed(seed);
}

/// Seeds the PRNG of every lane (ckernel.h's init_prng_seed, which is not an SFPU kernel's and so is ported here): the
/// seed register is written from the RISC, and 600 SFPNOPs follow, the wait the C++ LLK gives the seed.
fn init_prng_seed(seed: u32) {
    cfg_wr(PRNG_SEED_Seed_Val.addr, seed);
    for _ in 0..600 {
        tti!(SfpNop);
    }
}

/// The lanes' salt (make_lane_salt): the lane's number, offset so that lane zero has one too, spread over the word.
/// It is made at the start of every face, from the read-only lane LReg, as another operation may have used any
/// LReg since the face before.
#[inline(always)]
fn make_lane_salt() {
    tti!(SfpIAdd { imm: 407, src: LREG_LANE_ID, dest: 4, mode: IADD_IMM | IADD_CC_NONE });
    tti!(shift(14, 4, 5));
    tti!(SfpXor { imm: 0, src: 4, dest: 5, mode: 0 });
    tti!(shift(6, 5, SALT));
    tti!(SfpXor { imm: 0, src: 5, dest: SALT, mode: 0 });
}

/// The mixer's first step (begin_mix_uint32_mul24). The mixer takes the 32 bits `x` of LReg 0 to LReg 4, one to one:
///
/// ```text
/// x ^= x >> 8;  x ^= x >> 16;
/// x[22:0] *= 0x56594b (mod 2^23), x[31:23] as they are;
/// x ^= x << 8;  x ^= x >> 14;
/// ```
///
/// The multiplier is the low 23 bits of the constant 0.8373 (0x3f56594b), an odd number.
#[inline(always)]
fn begin_mix_uint32_mul24() {
    tti!(shift(-8, 0, 5));
}

/// The mixer's other steps (finish_mix_uint32_mul24), and the PRNG's next bits to LReg 0.
#[inline(always)]
fn finish_mix_uint32_mul24() {
    tti!(SfpXor { imm: 0, src: 5, dest: 0, mode: 0 });
    tti!(shift(-16, 0, 5));
    tti!(SfpXor { imm: 0, src: 0, dest: 5, mode: 0 });
    // The low 23 bits of the product.
    tti!(SfpMul24 { a: 5, b: LREG_0P8373, c: LREG_ZERO, dest: 4, mode: SFPMUL24_LOWER });
    // The PRNG is read here, in the cycle the next instruction would otherwise wait for the product.
    tti!(rand_prng(0));
    // The product takes the upper nine bits of the mixer's value back.
    tti!(SfpSetMan { imm: 0, src: 5, dest: 4, mode: SFPSETMAN_FROM_DEST });
    tti!(shift(8, 4, 5));
    tti!(SfpXor { imm: 0, src: 5, dest: 4, mode: 0 });
    tti!(shift(-14, 4, 5));
    tti!(SfpXor { imm: 0, src: 5, dest: 4, mode: 0 });
}

/// One vector of draws, and the row counter to the next vector (rand_row). The store is in the format the thread
/// reads Dst in, which is FP32 only with a 32-bit Dst: the operation needs one. It steps the row counter by the
/// address modifier every kernel leaves at two rows.
#[inline(always)]
fn rand_row(normalize_per_row: bool) {
    finish_mix_uint32_mul24();
    // The mixed value's low 31 bits, as a sign-magnitude integer rounded to FP32, less its sign: a value in
    // [0, 2^31].
    tti!(SfpCast { src: 4, dest: 6, mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpSetSgn { imm: 0, src: 6, dest: 6, mode: SETSGN_IMM });
    if normalize_per_row {
        tti!(SfpMulI { imm: ONE_OVER_2_POW_31, dest: 6, mode: MAD_NONE });
    }
    // The next vector's bits, salted.
    tti!(SfpIAdd { imm: 0, src: SALT, dest: 0, mode: IADD_CC_NONE });
    tti!(SfpMad { a: 6, b: SCALE, c: FROM, dest: 6, mode: MAD_NONE });
    // The next vector's mixer starts in the cycle the store would otherwise wait for the SFPMAD. After the face's
    // last vector its result is not used.
    begin_mix_uint32_mul24();
    tti!(SfpStore { lreg: 6, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
}

/// The vectors of a face (rand_rows).
#[inline(always)]
fn rand_rows(normalize_per_row: bool) {
    for _ in 0..FACE_VECTORS {
        rand_row(normalize_per_row);
    }
}

/// The face at the row counter takes draws from `[from, from + scale]`, both FP32 bit patterns (rand). The division
/// by 2^31 that takes the integers to `[0, 1]` goes into `scale` once, where the scale stays a normal number after
/// it; else (a scale below 2^-95, an infinity, a NaN) every vector is multiplied by 2^-31 on its way.
#[inline(never)]
pub fn rand(from: u32, scale: u32) {
    const EXPONENT_SHIFT: u32 = 23;
    const EXPONENT_MASK: u32 = 0xff;
    const NORMALIZATION_EXPONENT: u32 = 31;
    let scale_exponent = (scale >> EXPONENT_SHIFT) & EXPONENT_MASK;
    let normalize_per_row = scale_exponent <= NORMALIZATION_EXPONENT || scale_exponent == EXPONENT_MASK;
    let scale = if normalize_per_row { scale } else { scale - (NORMALIZATION_EXPONENT << EXPONENT_SHIFT) };

    push(SfpLoadI { lreg: SCALE, format: ImmFormat::Low16, imm: scale & 0xffff });
    push(SfpLoadI { lreg: SCALE, format: ImmFormat::High16, imm: scale >> 16 });
    push(SfpLoadI { lreg: FROM, format: ImmFormat::Low16, imm: from & 0xffff });
    push(SfpLoadI { lreg: FROM, format: ImmFormat::High16, imm: from >> 16 });

    make_lane_salt();
    // The first vector's bits, salted, and its mixer started.
    tti!(rand_prng(0));
    tti!(SfpIAdd { imm: 0, src: SALT, dest: 0, mode: IADD_CC_NONE });
    begin_mix_uint32_mul24();

    rand_rows(normalize_per_row);
}
