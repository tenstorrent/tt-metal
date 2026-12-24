// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Cumulative sum down the columns of a float tile, plain or compensated (ckernel_sfpu_cumsum.h), and the column
//! scan the cumulative product (cumprod.rs) shares with it.
//!
//! A call covers the whole tile in eight passes of four tile rows. A pass loads the four vectors that hold its rows
//! (the even and the odd columns of a face, and of the face beside it) and transposes them, which leaves one whole
//! tile row in each LReg; it scans those rows, transposes them back and stores them. The running column values stay
//! in LReg 4 to 7 from one call to the next, so the tiles of a column of tiles can form one scan: `first` restarts
//! it.
use super::*;
use crate::llk::kernels::math_common;

/// The first of pass `pass`'s vectors, past the row counter. A face is eight vectors, two for every four of its
/// rows; passes 0 to 3 cover faces 0 and 1 (rows 0, 4, 8, 12), passes 4 to 7 faces 2 and 3.
const fn pass_vector(pass: u32) -> u32 {
    (pass % 4) * 2 + (pass / 4) * 16
}

/// The vectors from a face to the face beside it.
const NEXT_FACE: u32 = 8;

/// Pass `PASS` of a column scan (tile_columns_pass): loads four rows of a face and of the face beside it into LReg
/// `LREG` to `LREG + 3`, transposes them, runs `scan` on them, transposes them back and stores them. SFPTRANSP
/// transposes LReg 0 to 3 and LReg 4 to 7 alike, so the four LRegs a pass does not load are turned into rows for
/// `scan` as well, and back after it.
#[inline(always)]
pub fn tile_columns_pass<const PASS: u32, const LREG: u32>(scan: impl Fn()) {
    tti!(dst_load(LREG, pass_vector(PASS)));
    tti!(dst_load(LREG + 1, pass_vector(PASS) + 1));
    tti!(dst_load(LREG + 2, pass_vector(PASS) + NEXT_FACE));
    tti!(dst_load(LREG + 3, pass_vector(PASS) + NEXT_FACE + 1));
    tti!(SfpTransp);
    scan();
    tti!(SfpTransp);
    tti!(dst_store(LREG, pass_vector(PASS)));
    tti!(dst_store(LREG + 1, pass_vector(PASS) + 1));
    tti!(dst_store(LREG + 2, pass_vector(PASS) + NEXT_FACE));
    tti!(dst_store(LREG + 3, pass_vector(PASS) + NEXT_FACE + 1));
}

/// LReg 4 to 7, which carry the running column values between tiles, to the constant in LReg `VALUE`
/// (set_carried_lregs).
#[inline(always)]
pub fn set_carried_lregs<const VALUE: u32>() {
    tti!(SfpMov { src: VALUE, dest: 4, mode: MOV_NONE });
    tti!(SfpMov { src: VALUE, dest: 5, mode: MOV_NONE });
    tti!(SfpMov { src: VALUE, dest: 6, mode: MOV_NONE });
    tti!(SfpMov { src: VALUE, dest: 7, mode: MOV_NONE });
}

/// Scans each column of the tile top to bottom in eight passes (scan_tile_columns). Even passes are on LReg 0 to 3
/// and odd passes on LReg 4 to 7, so a pass goes on from the last row of the pass before it, and LReg 4 to 7 carry
/// the running column values between calls; cumsum and cumprod set them on `first`.
///
/// `scan_low` and `scan_high` are the scan of a pass's four rows in LReg 0 to 3 and in LReg 4 to 7. The C++ init
/// records the two, one after the other, in the replay buffer, and each C++ pass replays its half; the passes here
/// issue it.
#[inline(always)]
pub fn scan_tile_columns(scan_low: impl Fn(), scan_high: impl Fn()) {
    tile_columns_pass::<0, 0>(&scan_low);
    tile_columns_pass::<1, 4>(&scan_high);
    tile_columns_pass::<2, 0>(&scan_low);
    tile_columns_pass::<3, 4>(&scan_high);
    tile_columns_pass::<4, 0>(&scan_low);
    tile_columns_pass::<5, 4>(&scan_high);
    tile_columns_pass::<6, 0>(&scan_low);
    tile_columns_pass::<7, 4>(&scan_high);
}

/// The row counters to zero (cumsum_init). The C++ init then records the add chain in the replay buffer without
/// running it, which issues nothing; `calculate` issues the chain. Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
}

/// The adds of a pass on LReg `LREG` to `LREG + 3`: half of the chain cumsum_init records. Each row takes the sum
/// above it; the first row's is in the last LReg of the other half (LReg 7 for LReg 0), where the pass before, or
/// the tile before, left it. One copy of each half, called where the C++ replays it.
#[inline(never)]
fn add_rows<const LREG: u32>() {
    tti!(SfpAdd { a: LREG_ONE, b: (LREG + 7) % 8, c: LREG, dest: LREG, mode: MAD_NONE });
    // The C++ chain has an SFPNOP after every SFPADD: the next SFPADD reads the sum.
    tti!(SfpNop);
    tti!(SfpAdd { a: LREG_ONE, b: LREG, c: LREG + 1, dest: LREG + 1, mode: MAD_NONE });
    tti!(SfpNop);
    tti!(SfpAdd { a: LREG_ONE, b: LREG + 1, c: LREG + 2, dest: LREG + 2, mode: MAD_NONE });
    tti!(SfpNop);
    tti!(SfpAdd { a: LREG_ONE, b: LREG + 2, c: LREG + 3, dest: LREG + 3, mode: MAD_NONE });
    tti!(SfpNop);
}

/// The whole tile's columns to their running sums, top to bottom (calculate_cumsum). `first` starts the sums from
/// zero; otherwise they go on from the tile of the call before.
pub fn calculate(first: bool) {
    if first {
        set_carried_lregs::<LREG_ZERO>();
    }
    scan_tile_columns(add_rows::<0>, add_rows::<4>);
}

/// The row counters to zero (cumsum_compensated_init). Follows the frame's `init`.
pub fn compensated_init() {
    math_common::reset_counters();
}

/// -255 as SFPIADD's 12-bit immediate: what takes the biased exponent of an infinity or a NaN to zero.
const MINUS_MAX_EXPONENT: u32 = (-255i32 as u32) & 0xfff;

/// Every lane's flag set again, with the enabling of lanes by their flags left as it is (the C++ header's
/// `TTI_SFPENCC(0, 0, 0, 0)`).
const ALL_FLAGS: SfpEnCc = SfpEnCc { imm: 0, dest: 0, mode: 0 };

/// LReg `lreg` rounded to the nearest BF16 in place, ahead of a store to a 16-bit Dst. A float conversion does not
/// read `b`; the C++ header names the constant zero there.
const fn to_bf16_nearest(lreg: u32) -> SfpStochRnd {
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: lreg, dest: lreg, mode: STOCH_FP32_TO_BF16 }
}

/// One row of the compensated (Kahan) scan (compensated_scan_row): y = x - c, t = s + y, c = (t - s) - y, and c = 0
/// where t - s is not finite. x, then t, is in LReg `ROW`, s in LReg `S` and c in LReg 6; LReg 4 and 5 hold y and
/// t - s. An SFPADD with `MAD_NEGATE_A` is `c - b`: its `a` is 1.0.
#[inline(always)]
fn compensated_scan_row<const ROW: u32, const S: u32>() {
    tti!(SfpAdd { a: LREG_ONE, b: 6, c: ROW, dest: 4, mode: MAD_NEGATE_A });
    tti!(SfpAdd { a: LREG_ONE, b: S, c: 4, dest: ROW, mode: MAD_NONE });
    tti!(SfpAdd { a: LREG_ONE, b: S, c: ROW, dest: 5, mode: MAD_NEGATE_A });
    tti!(SfpAdd { a: LREG_ONE, b: 4, c: 5, dest: 6, mode: MAD_NEGATE_A });
    // t - s is an infinity or a NaN exactly when its biased exponent is 255: the exponent less 255 is then not
    // negative, and c becomes zero in those lanes.
    tti!(SfpExExp { imm: 0, src: 5, dest: 5, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: MINUS_MAX_EXPONENT, src: 5, dest: 5, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMov { src: LREG_ZERO, dest: 6, mode: MOV_NONE });
    tti!(ALL_FLAGS);
}

/// The four rows of a compensated pass, in LReg 0 to 3 (the scan of compensated_scan_pass). The pass's two
/// transposes cancel out on LReg 4 to 7, so the sum and the compensation stay in LReg 7 and LReg 6 between passes.
/// With a 16-bit Dst the outputs are rounded to BF16 here. One copy, called by every pass.
#[inline(never)]
fn compensated_scan_rows(is_fp32_dest_acc_en: bool) {
    compensated_scan_row::<0, 7>();
    compensated_scan_row::<1, 0>();
    compensated_scan_row::<2, 1>();
    compensated_scan_row::<3, 2>();
    tti!(SfpMov { src: 3, dest: 7, mode: MOV_NONE });
    if !is_fp32_dest_acc_en {
        // SFPSTORE truncates into a 16-bit Dst, so the outputs are rounded to nearest first. The sum carried in
        // LReg 7 stays FP32.
        tti!(to_bf16_nearest(0));
        tti!(to_bf16_nearest(1));
        tti!(to_bf16_nearest(2));
        tti!(to_bf16_nearest(3));
    }
}

/// Pass `PASS` of the compensated scan, always on LReg 0 to 3 (compensated_scan_pass).
#[inline(always)]
fn compensated_scan_pass<const PASS: u32>(is_fp32_dest_acc_en: bool) {
    tile_columns_pass::<PASS, 0>(|| compensated_scan_rows(is_fp32_dest_acc_en));
}

/// The whole tile's columns to their running sums, top to bottom, with the rounding error of every add carried
/// into the next (calculate_cumsum_compensated): like `calculate`, with the compensation in LReg 6 beside the
/// running sum in LReg 7. `first` starts both from zero.
pub fn calculate_compensated(first: bool, is_fp32_dest_acc_en: bool) {
    if first {
        // The passes transpose LReg 4 to 7 as a block, so all four are cleared, not only LReg 6 and 7.
        set_carried_lregs::<LREG_ZERO>();
    }
    compensated_scan_pass::<0>(is_fp32_dest_acc_en);
    compensated_scan_pass::<1>(is_fp32_dest_acc_en);
    compensated_scan_pass::<2>(is_fp32_dest_acc_en);
    compensated_scan_pass::<3>(is_fp32_dest_acc_en);
    compensated_scan_pass::<4>(is_fp32_dest_acc_en);
    compensated_scan_pass::<5>(is_fp32_dest_acc_en);
    compensated_scan_pass::<6>(is_fp32_dest_acc_en);
    compensated_scan_pass::<7>(is_fp32_dest_acc_en);
}
