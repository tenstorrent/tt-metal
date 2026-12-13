// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, math thread, copy on Blackhole. Written only in HAL calls (tt_llk_blackhole/llk_lib/hal/), except where
// noted. The math thread's part of a Compute API copy; the unpackers' part is unpack.h. The shape of an op:
// llk_lib/thread.h.
//
//   copy_params                 one struct; copy_configure and copy_execute take the same one
//   copy_params_from(Plan)      fills it from the Resolver's Plan
//   copy_configure<P>()         through SrcA: Dest mode, ALU formats and the Src zero flag (math_common.h; copy's
//                               value is copy_src_zero_flag, 1.0's copy_init), the
//                               address modifiers, the row counters. Straight to Dest: the address modifier its
//                               ZEROACCs name, the row counters
//   copy_execute<P>(dest_row)   every tile into Dest from dest_row. Straight to Dest: the hand-off with the unpackers,
//                               then the zero-flag clears, then with transpose each tile transposed in Dest
//   copy<On, Plan>(counts, dest_row)
//                               the per-thread call the Compute API makes: configures and executes, only when this
//                               build is for thread On (the math thread). counts (WorkCounts) is the run-time side
//                               of the Plan's Work, and is empty: copy takes no run-time size
//
// Through SrcA into a 32-bit Dest, plain (no tilize, no transpose): the tile as SrcA + 0 with ELWADD against a cleared
// SrcB bank, as 1.0's datacopy (copy_through_fpu: why not MOVA2D). Otherwise:
// Through SrcA. The unpacker writes one whole tile into a SrcA bank (64 rows: faces 0, 1, 2, 3, 16 rows each) and
// hands the bank over. Math points its Dest offset at the tile's first row and moves the 64 rows with MOVA2D, eight
// rows per instruction; between them an address modifier (copy_next_rows) moves the SrcA and Dest counters on by
// eight rows, and after the last one another (copy_rows_done) puts them back to 0. Then math flips SrcA, which gives
// the bank back to the unpacker. MOVA2D writes 16-bit datums to a 16-bit Dest and widens to 32 bits when Dest is
// 32-bit (on Blackhole, ALU_ACC_CTRL_Fp32_enabled makes MOVA2D treat SrcA as TF32; ISA: MOVA2D). With transpose,
// the unpacker has already transposed inside each face; math moves Src face f to Dest face copy_dest_face(f), which
// swaps faces 1 and 2.
//
// Tilize (copy_modifiers::tilize, extension llk2.ext.tilize). The unpacker makes each tile from row-major L1 in
// tileize mode, through SrcA, where its rows come out interleaved (unpack.h, "Row-major streams"): SrcA row 2k is
// the left half of tile row k (face 0), row 2k + 1 its right half (face 1), and rows 32 + 2k, 33 + 2k the same for
// tile row 16 + k (faces 2 and 3). Math puts them in face order, so that Dest holds an ordinary tile and pack is
// unchanged: MOVA2D moves the 64 rows as they are (eight rows per instruction, the only MOVA2D Blackhole's
// simulator models), then MOVD2B one row at a time into SrcB in face order (Dest rows 2k, 2k + 1, 32 + 2k, 33 + 2k
// to SrcB rows k, 16 + k, 32 + k, 48 + k), then MOVB2D the 64 rows back over the tile, four rows per instruction.
// The SrcB bank comes from unpacker 1, handed over cleared with each tile (unpack.h, src_b_bank_per_tile); the moves
// convert by SrcA's configured format (BF16, the implied format off), which keeps every BF16 datum, in a 16-bit Dest
// and in a 32-bit one. LLK 1.0 moves the interleaved rows as they are (MOVA2D, or ELWADD with a 32-bit Dest) and has the packer
// undo the interleave (PackMode::Tilize).
//
// Untilize (copy_modifiers::untilize, extension llk2.ext.untilize). Through SrcA as plain, but math places each face
// where pack<.untilize>'s strided read takes it (pack.h, "untilize"), with the rows as MOVA2D immediates from acc's
// first row and the counters held: faces 0 and 1 of tile t at rows 128 + 32 t, faces 2 and 3 at 32 t, the rows LLK
// 1.0's fast_untilize math (llk_math_fast_untilize.h) gives the faces in the order they reach SrcA. configure also
// turns Dest's address remap on, once per kernel launch (copy_enable_dest_remap): a departure from the shape, as
// matmul's configure record is, because the mode must not change under a Dest access in flight (1.0 waits for every
// unit and for pack to give back Dest each time; here only the first call of a launch, when nothing of it is in flight).
// copy_modifiers::dest_remap turns it on the same way for an ordinary copy whose tiles a pack<.untilize> of Dest tiles
// reads (1.0's pack_untilize). The remap is a permutation of Dest rows within every 64 rows that every unit applies
// alike (tt-isa-documentation, Dst.md: Adj16), so it changes nothing for the other ops; a section zeroed under one
// mapping is zero under the other.
//
// Straight to Dest (unpack.h, "Unpack to Dest"). Math tells the unpacker where to write and waits until it has:
//   1. wait until math's own earlier Dest writes are done (semaphore MATH_DONE, math_done_sync: posted from the math
//      pipe once it is idle, then taken back by the RISC-V)
//   2. send acc's Dest row (absolute: a Dest ring's tensors start at their section's row) through the mailbox.
//      Math owns the section by now (the ring's reserve waited on math); the unpack thread's reserve does not wait,
//      so this mailbox is what keeps the unpacker out of a section the packer still reads
//   3. stall math until the unpacker posts UNPACK_TO_DEST, then take it
//   4. mark every written face's rows as written (ZEROACC clear-zero-flags): on Blackhole, an unpack to Dest in the
//      same cycle as a packer ZEROACC loses its zero-flag clear.
//      A face ZEROACC applies its address modifier, and Blackhole picks the Dest half it works in from offset + index
//      + the Dest row counter (tt-isa-documentation, ZEROACC.md). So configure programs a slot that moves nothing
//      (addr_mod_hold, math_common.h) and resets the counters, as eltwise_binary.h and reduce.h do for their ZEROACCs: with a slot left
//      as "Dest on by eight rows" by an earlier op, the counter would move on with every face, and after enough
//      copies the clears would land in the other half (test_llk2_copy_to_dest_repeat).
//
// Transposed straight to Dest (extension llk2.ext.copy_transpose32). The unpacker cannot transpose on the way to Dest,
// so after the hand-off math transposes each tile in place, keeping all 32 bits. The FPU moves 16-bit halves, so
// every datum goes through SrcB twice, with the Src format forced (implied SrcA format off) to pick the half:
//   low halves   SrcA format BF16: per face, MOVD2B of the low 16 bits into SrcB rows 16..31, TRNSPSRCB (transposes
//                those rows), MOVB2A into SrcA face f. SrcA now holds every face's low halves, transposed
//   high halves  SrcA format TF32: per face, MOVD2B, TRNSPSRCB, MOVB2D back to Dest: faces 0 and 3 in place, face 2
//                into face 1's rows, face 1 (parked in SrcA rows 0..15) into face 2's rows
//   low halves   Fp32_enabled off, SrcA format FP32: MOVA2D DEST_32B_LOW writes each face's transposed low halves
//                into the low 16 bits of its mirrored face (face 0's before face 1's high halves take SrcA rows 0..15)
// The Src zero flag is off for the sequence (a datum whose half has a zero exponent field is not a zero), and the
// implied format, Fp32_enabled and the zero flag are put back after it (SrcA's configured format is left at FP32:
// nothing reads it once the implied format is back on). The two Src banks are scratch: the unpackers
// hand math a cleared pair per tile behind the tiles (unpack.h, unpack_dest_give_banks), math waits for them and gives
// both back with a flip after the tile. The sequence is tt-llk's _llk_math_transpose_dest_<true, true>
// (llk_math_transpose_dest.h, transpose_dest_32b: faces and their contents transposed in Dest), instruction for
// instruction, with its replays written out. LLK 1.0's transpose_tile does the same in two parts: the unpacker swaps
// faces 1 and 2 on the way to Dest, then _llk_math_transpose_dest_<false, true>; both are exact moves of the same bits.
//
// Departures from the shape (llk_lib/thread.h), straight to Dest only, and why:
//   - the op takes Dest over inside execute, by its own protocol with the unpack thread (the two semaphores and the
//     mailbox above) and not through sync.h. Forced by the hardware: the unpacker writes Dest from the unpack thread,
//     and only math can tell when the FPU and SFPU have left Dest; sync.h has no unpack <-> math hand-off.
//
// Ported from: llk_math_eltwise_unary_datacopy.h (A2D, no broadcast; its unpack-to-Dest handshake), the face
// reorder of transpose_wh_tile, and llk_math_transpose_dest.h (32-bit, transpose_of_faces) for the in-Dest transpose.
//
// Not HAL: nothing.

#pragma once

#include <cstdint>
#include <utility>

#include "hal/cfg.h"
#include "hal/dst.h"
#include "hal/fpu.h"
#include "hal/move.h"
#include "hal/src.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "llk_lib/math_common.h" // configure_math_formats, set_addr_mod, dest_half_first_row
#include "llk_lib/platform/mailbox.h"
#include "llk_lib/platform/move.h" // MOVB2A
#include "llk_lib/semaphores.h" // math_done_sync, unpack_to_dest_sync
#include "llk_lib/thread.h"
#include "resolver/work_counts.h"

namespace llk::llk_lib
{

namespace cfg = hal::cfg;
using hal::sync::SemaphoreCondition;
using hal::sync::StallCondition;
using hal::sync::StallTarget;

// ---- parameters -----------------------------------------------------------------------------------------------------

/// Parameters of copy on the math thread. configure and execute take the same struct.
struct copy_params
{
    std::uint32_t face_r_dim; ///< rows per face
    std::uint32_t num_faces;  ///< faces per tile
    std::uint32_t tiles;      ///< tiles to copy, in L1 order, to consecutive Dest tiles
    bool to_dest;             ///< the unpacker writes Dest itself; math only hands off
    bool transpose;           ///< through SrcA: move the faces in transposed order (the unpacker transposed inside each
                              ///< face). Straight to Dest: transpose each tile in Dest after the unpack
    bool dest_fp32;           ///< 32-bit Dest mode
    DataFormat src_a_format;  ///< the format in SrcA, which MOVA2D reads
    bool tilize;              ///< through SrcA, rows interleaved by the unpacker's tileize mode: move them into face order
    bool row_major;           ///< a tilize (reordered or not): the Src zero flag follows the operand rule (copy_src_zero_flag)
    bool add_zero;            ///< through SrcA into a 32-bit Dest, plain: ELWADD SrcA + a cleared SrcB bank, not MOVA2D
                              ///< (resolver/copy.h copy_adds_zero; see copy_through_fpu)
    bool untilize = false;    ///< through SrcA into a 16-bit Dest: place the faces as pack<.untilize> reads them (copy_untilize_tile)
    bool dest_remap = false;  ///< turn Dest's address remap on first, once per launch (copy_enable_dest_remap)
};

/// The Plan of a copy as math parameters.
constexpr copy_params copy_params_from(const Plan& plan)
{
    return {
        .face_r_dim   = plan.work.face_r_dim,
        .num_faces    = plan.work.num_faces,
        .tiles        = plan.work.tile_rows * plan.work.tile_cols,
        .to_dest      = plan.in0.to == Where::Dest,
        .transpose    = plan.math.transpose_faces,
        .dest_fp32    = plan.math.dest_fp32,
        .src_a_format = plan.math.format,
        // Straight to Dest, or with the rows left interleaved: no reorder (resolver/copy.h); a plain MOVA2D transfer.
        .tilize       = plan.in0.layout == Layout::RowMajor && plan.in0.to != Where::Dest && !plan.math.interleaved_rows,
        .row_major    = plan.in0.layout == Layout::RowMajor,
        .add_zero     = plan.in0.to == Where::SrcA && plan.in0.layout != Layout::RowMajor && !plan.math.transpose_faces && plan.math.dest_fp32,
        .untilize     = plan.math.untilize,
        .dest_remap   = plan.math.dest_remap,
    };
}

// ---- constants and helpers ------------------------------------------------------------------------------------------

inline constexpr std::uint8_t copy_next_rows = 0; ///< address modifier slot: SrcA and Dest counters on by one MOVA2D (eight rows)
inline constexpr std::uint8_t copy_rows_done = 1; ///< address modifier slot: SrcA and Dest counters back to 0, after a transfer's last MOVA2D

/// The Dest face that Src face f goes to: itself, or with transpose the face mirrored over the diagonal
/// (face (r, c) -> face (c, r): 1 <-> 2).
constexpr std::uint32_t copy_dest_face(const copy_params& params, std::uint32_t f)
{
    return params.transpose ? (f % faces_per_face_row) * faces_per_face_row + f / faces_per_face_row : f;
}

/// Moves Rows rows from SrcA row Src to Dest row Dst (relative to the Dest offset). A transfer is several MOVA2Ds
/// of eight rows; the counters carry each on to the next eight and are back at 0 after the last.
template <std::uint32_t Src, std::uint32_t Dst, hal::move::RowCount Rows>
inline __attribute__((always_inline)) void copy_move_rows()
{
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row = Src, .destination_row = Dst, .address_mode = copy_next_rows, .number_of_rows = Rows, .final_address_mode = copy_rows_done}>();
}

/// Moves Src face F of the current SrcA bank to its Dest face.
template <copy_params P, std::uint32_t F>
inline __attribute__((always_inline)) void copy_move_face()
{
    copy_move_rows<F * P.face_r_dim, copy_dest_face(P, F) * P.face_r_dim, hal::move::rows::Face>();
}

template <DataFormat Fmt>
inline __attribute__((always_inline)) void copy_tr_src_a_format();

inline constexpr std::uint8_t copy_tilize_next_row = 2; ///< address modifier slot: SrcB counter on by one row, Dest by two

/// Tilize: MOVD2B, one row: Dest row DestRow (from the Dest offset and counter) into SrcB row SrcBRow (from the SrcB
/// counter), then address modifier Slot.
template <std::uint32_t DestRow, std::uint32_t SrcBRow, std::uint8_t Slot>
inline __attribute__((always_inline)) void copy_tilize_dest_row_to_srcb()
{
    hal::move::run<hal::move::Transfer<hal::move::Dst, hal::move::SrcB> {
        .source_row = DestRow, .destination_row = SrcBRow, .address_mode = Slot, .number_of_rows = hal::move::rows::One}>();
}

/// Tilize: MOVB2D, four rows (its most without a broadcast): SrcB rows Row.. to Dest rows Row.. (from the Dest
/// offset), for every Row in Rows.
template <std::uint32_t... Rows>
inline __attribute__((always_inline)) void copy_tilize_srcb_to_dest()
{
    (hal::move::run<hal::move::Transfer<hal::move::SrcB, hal::move::Dst> {
         .source_row = Rows, .destination_row = Rows, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::Four}>(),
     ...);
}

/// Tilize: one tile from the current SrcA bank (rows interleaved, see the file comment) into face order at the Dest
/// offset, through the SrcB bank the unpacker handed over with it. Both banks go back to the unpackers.
template <copy_params P>
inline __attribute__((always_inline)) void copy_tilize_tile()
{
    using namespace hal::counters::rwc;
    // 1. The interleaved rows as they are, then SrcA back to the unpacker.
    copy_move_rows<0, 0, hal::move::rows::faces<P.num_faces>()>();
    set<MathCounter {.src_a = Set(0), .dest = Set(0), .flip = Src::A}>();
    // 2. MOVD2B does not wait for its bank or for the MOVA2Ds' Dest writes. The implied format off: the moves convert
    //    by SrcA's configured format (BF16), not the SrcB bank's (cleared by the unpacker: none).
    hal::sync::wait::stall<StallTarget::Math, StallCondition::MathIdle | StallCondition::SrcBValid>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DisableImpliedFmt[cfg::SrcA], cfg::Sec::S0, 1>();
    copy_tr_src_a_format<DataFormat::Float16_b>();
    // 3. Each Dest row to its face-order row of SrcB: Dest rows 2k, 2k + 1, 32 + 2k, 33 + 2k to SrcB rows k, 16 + k,
    //    32 + k, 48 + k; the last of the four moves the Dest counter on by two and SrcB's by one.
    for (std::uint32_t k = 0; k < P.face_r_dim; k++)
    {
        copy_tilize_dest_row_to_srcb<0, 0, addr_mod_hold>();
        copy_tilize_dest_row_to_srcb<1, max_face_rows, addr_mod_hold>();
        copy_tilize_dest_row_to_srcb<2 * max_face_rows, 2 * max_face_rows, addr_mod_hold>();
        copy_tilize_dest_row_to_srcb<2 * max_face_rows + 1, 3 * max_face_rows, copy_tilize_next_row>();
    }
    set<MathCounter {.src_b = Set(0), .dest = Set(0)}>();
    // 4. The tile in face order back over the interleaved one.
    copy_tilize_srcb_to_dest<0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60>();
    // The implied SrcA format back on, as configure_math_formats sets it, and AluFormatSpecReg0::SrcA to the stream's
    // format (configure_math_formats does not write that field; with the implied format on nothing reads it). Then SrcB
    // back to the unpacker.
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DisableImpliedFmt[cfg::SrcA], cfg::Sec::S0, 0>();
    copy_tr_src_a_format<P.src_a_format>();
    set<MathCounter {.src_b = Set(0), .dest = Set(0), .flip = Src::B}>();
}

// In-Dest transpose (32-bit Dest; see the file comment). Address modifier slots, as tt-llk's
// transpose_dest_configure_addrmod<true> (its ADDR_MOD_1, nothing moves, is addr_mod_hold):
inline constexpr std::uint8_t copy_tr_next_face     = 0; ///< Dest counter on by one face
inline constexpr std::uint8_t copy_tr_next_face_ab  = 2; ///< SrcA and Dest counters on by one face
inline constexpr std::uint8_t copy_tr_counters_done = 3; ///< SrcA and Dest counters back to 0
inline constexpr std::uint32_t copy_tr_srcb_row     = 16; ///< TRNSPSRCB transposes SrcB rows 16..31
inline constexpr std::uint32_t copy_tr_rows_per_move = 4; ///< rows of one MOVD2B / MOVB2D / MOVB2A here

/// MOVD2B, four rows: Dest rows Row..Row+3 (relative to the Dest offset and counter), the low or high 16 bits of each
/// datum, into SrcB rows copy_tr_srcb_row + Row.
template <std::uint32_t Row, bool Low>
inline __attribute__((always_inline)) void copy_tr_dest_to_srcb()
{
    hal::move::run<hal::move::Transfer<hal::move::Dst, hal::move::SrcB> {
        .source_row       = Row,
        .destination_row  = copy_tr_srcb_row + Row,
        .address_mode     = addr_mod_hold,
        .number_of_rows   = hal::move::rows::Four,
        .source_32bit_low = Low}>();
}

/// One face's 16 rows (at the Dest counter) into SrcB rows 16..31, transposed.
template <bool Low>
inline __attribute__((always_inline)) void copy_tr_face_to_srcb()
{
    copy_tr_dest_to_srcb<0, Low>();
    copy_tr_dest_to_srcb<4, Low>();
    copy_tr_dest_to_srcb<8, Low>();
    copy_tr_dest_to_srcb<12, Low>();
    hal::src<hal::SrcB>.transpose();
}

/// MOVB2D, four rows: SrcB rows copy_tr_srcb_row + Row.. to Dest rows DestRow.. (counter-relative, masked: may be
/// negative), then address modifier Slot.
template <std::uint32_t Row, std::uint32_t DestRow, std::uint8_t Slot>
inline __attribute__((always_inline)) void copy_tr_srcb_to_dest()
{
    hal::move::run<hal::move::Transfer<hal::move::SrcB, hal::move::Dst> {
        .source_row             = copy_tr_srcb_row + Row,
        .destination_row        = DestRow & max_dest_counter_step,
        .destination_addressing = hal::move::RowAddressing::CounterRelative,
        .address_mode           = Slot,
        .number_of_rows         = hal::move::rows::Four}>();
}

/// The transposed face in SrcB rows 16..31 back to the Dest face at the counter plus DestOffset rows; the last move
/// takes address modifier LastSlot.
template <std::int32_t DestOffset, std::uint8_t LastSlot>
inline __attribute__((always_inline)) void copy_tr_srcb_face_to_dest()
{
    copy_tr_srcb_to_dest<0, static_cast<std::uint32_t>(DestOffset + 0), addr_mod_hold>();
    copy_tr_srcb_to_dest<4, static_cast<std::uint32_t>(DestOffset + 4), addr_mod_hold>();
    copy_tr_srcb_to_dest<8, static_cast<std::uint32_t>(DestOffset + 8), addr_mod_hold>();
    copy_tr_srcb_to_dest<12, static_cast<std::uint32_t>(DestOffset + 12), LastSlot>();
}

/// The transposed face in SrcB rows 16..31 to SrcA rows 0..15 (from the SrcA counter); the last move takes LastSlot.
template <std::uint8_t LastSlot>
inline __attribute__((always_inline)) void copy_tr_srcb_face_to_srca()
{
    platform::move_srcb_to_srca_four_rows<0, copy_tr_srcb_row + 0, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<4, copy_tr_srcb_row + 4, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<8, copy_tr_srcb_row + 8, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<12, copy_tr_srcb_row + 12, LastSlot>();
}

/// MOVA2D, eight rows: SrcA rows SrcRow.. (from the SrcA counter) to Dest rows DestRow.. (from the Dest counter), the
/// whole datum or, with Low, into the low 16 bits of each 32-bit datum; then address modifier Slot.
template <std::uint32_t SrcRow, std::uint32_t DestRow, bool Low, std::uint8_t Slot = addr_mod_hold>
inline __attribute__((always_inline)) void copy_tr_srca_to_dest()
{
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row            = SrcRow,
        .destination_row       = DestRow,
        .address_mode          = Slot,
        .number_of_rows        = hal::move::rows::Eight,
        .destination_32bit_low = Low}>();
}

/// The format math reads SrcA in (and, with the implied format off, MOVD2B / MOVB2D convert by).
template <DataFormat Fmt>
inline __attribute__((always_inline)) void copy_tr_src_a_format()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg0::SrcA, cfg::Sec::S0, format_id(Fmt)>();
}

/// Fp32_enabled: MOVA2D DEST_32B_LOW writes only with it off (Blackhole; tt-llk's transpose_dest_32b).
template <bool On>
inline __attribute__((always_inline)) void copy_tr_fp32_enabled()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S0, On ? 1u : 0u>();
}

/// One tile, at Dest row tile_row (absolute), transposed in Dest with all 32 bits (see the file comment). Math holds a
/// SrcA and a SrcB bank from the unpackers for it and gives both back at the end.
template <copy_params P>
inline __attribute__((always_inline)) void copy_transpose_in_dest(std::uint32_t tile_row)
{
    using namespace hal::counters::rwc;
    set_math_dest_row(tile_row);
    reset_math_counters();
    // MOVB2A and MOVD2B do not wait for their Src bank: wait for both, and for earlier math and SFPU work.
    hal::sync::wait::stall<StallTarget::Math, StallCondition::SfpuIdle | StallCondition::MathIdle | StallCondition::SrcAValid | StallCondition::SrcBValid>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Zero_Flag_disabled_src, cfg::Sec::S0, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DisableImpliedFmt[cfg::SrcA], cfg::Sec::S0, 1>();

    // Low halves of every face, transposed, into SrcA faces 0..3. The counters: Dest and SrcA on by a face per face,
    // back to 0 after the last.
    copy_tr_src_a_format<DataFormat::Float16_b>();
    copy_tr_face_to_srcb<true>();
    copy_tr_srcb_face_to_srca<copy_tr_next_face_ab>();
    copy_tr_face_to_srcb<true>();
    copy_tr_srcb_face_to_srca<copy_tr_next_face_ab>();
    copy_tr_face_to_srcb<true>();
    copy_tr_srcb_face_to_srca<copy_tr_next_face_ab>();
    copy_tr_face_to_srcb<true>();
    copy_tr_srcb_face_to_srca<copy_tr_counters_done>();

    // Face 0: high halves in place, then its low halves from SrcA rows 0..15. Dest counter to face 1.
    copy_tr_src_a_format<DataFormat::Tf32>();
    copy_tr_face_to_srcb<false>();
    copy_tr_srcb_face_to_dest<0, addr_mod_hold>();
    copy_tr_fp32_enabled<false>();
    copy_tr_src_a_format<DataFormat::Float32>();
    copy_tr_srca_to_dest<0, 0, true>();
    copy_tr_srca_to_dest<8, 8, true, copy_tr_next_face>();
    copy_tr_fp32_enabled<true>();

    // Face 1: high halves transposed into SrcA rows 0..15 (parked). Dest counter to face 2.
    copy_tr_src_a_format<DataFormat::Tf32>();
    copy_tr_face_to_srcb<false>();
    copy_tr_srcb_face_to_srca<copy_tr_next_face>();

    // Face 2: high halves into face 1's rows; then face 1's parked high halves into face 2's rows. Dest counter to
    // face 3.
    copy_tr_face_to_srcb<false>();
    copy_tr_srcb_face_to_dest<-static_cast<std::int32_t>(max_face_rows), addr_mod_hold>();
    copy_tr_srca_to_dest<0, 0, false>();
    copy_tr_srca_to_dest<8, 8, false, copy_tr_next_face>();

    // Face 3: high halves in place; counters back to 0.
    copy_tr_face_to_srcb<false>();
    copy_tr_srcb_face_to_dest<0, copy_tr_counters_done>();

    // Low halves of faces 1, 2, 3 into their mirrored faces.
    copy_tr_fp32_enabled<false>();
    copy_tr_src_a_format<DataFormat::Float32>();
    copy_tr_srca_to_dest<16, 32, true>();
    copy_tr_srca_to_dest<24, 40, true>();
    copy_tr_srca_to_dest<32, 16, true>();
    copy_tr_srca_to_dest<40, 24, true>();
    copy_tr_srca_to_dest<48, 48, true>();
    copy_tr_srca_to_dest<56, 56, true>();

    // Put back what configure_math_formats set: the implied SrcA format (on), Fp32_enabled and the Src zero flag.
    // AluFormatSpecReg0::SrcA stays Float32: configure_math_formats does not write it, and with the implied format on
    // no later move or FPU op reads it. Then both banks back to the unpackers.
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DisableImpliedFmt[cfg::SrcA], cfg::Sec::S0, 0>();
    copy_tr_fp32_enabled<true>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Zero_Flag_disabled_src, cfg::Sec::S0, src_zero_flag_disabled(P.src_a_format, P.src_a_format) ? 1u : 0u>();
    set<MathCounter {.src_a = Set(0), .src_b = Set(0), .dest = Set(0), .flip = Src::A | Src::B}>();
}

// ---- configure ------------------------------------------------------------------------------------------------------

/// The Src zero flag (ALU_ACC_CTRL_Zero_Flag_disabled_src) a plain copy runs with: 1.0's copy_init
/// (_configure_copy_zero_flag_state_, cmath_common.h, from the CB's unpack dst format = SrcA's register format).
/// 1 except for FP8 sources (Fp8_e4m3, Lf8), whose zero widens to a SrcA datum with a nonzero residual and must be
/// flushed to read back as 0. With a 16-bit Dest (MOVA2D) 1 keeps every SrcA datum whose exponent field is 0
/// (denormals, -0.0); with a 32-bit Dest (ELWADD, copy_through_fpu) the add still flushes those, and 1 changes how the
/// smallest normals come out. Coordinator decision P2-DN1 (pg_gp3 wneg on silicon).
/// Only plain copies take it: tilize and transpose keep the operand rule (1.0's tilize_init / transpose_wh_init do
/// not run copy_init's flag write; the straight-to-Dest transpose sets the flag itself, copy_transpose_in_dest).
/// ttsim flushes SrcA denormals whatever the flag says: only silicon shows the difference.
// ---- untilize: the Dest layout pack<.untilize> reads ------------------------------------------------------------------

/// Dest rows, from acc's first row, of the first face pair (faces 0 and 1) of every tile: rows 128 + 32 t ..
inline constexpr std::uint32_t copy_untilize_first_pair_row = 128;
/// Dest rows one tile's face pair takes: two faces of 16 rows.
inline constexpr std::uint32_t copy_untilize_tile_rows = 2 * max_face_rows;

/// The Dest row, from acc's first row, of face f of tile t: faces 0 and 1 at 128 + 32 t, faces 2 and 3 at 32 t (LLK
/// 1.0's llk_math_fast_untilize.h, which writes the faces in the order they arrive in SrcA the same way).
constexpr std::uint32_t copy_untilize_face_row(std::uint32_t tile, std::uint32_t face)
{
    return (face < faces_per_face_row ? copy_untilize_first_pair_row : 0) + tile * copy_untilize_tile_rows + (face % faces_per_face_row) * max_face_rows;
}

/// Math thread, this kernel launch: Dest's address remap (DEST_ACCESS_CFG remap_addrs and swizzle_32b) is on. In
/// .bss: false at every launch.
inline bool copy_dest_remap_on = false;

/// Turns Dest's address remap on, once per kernel launch: the packer's strided read (pack<.untilize>) reads rows 16
/// apart only with it (LLK 1.0's _llk_math_reconfig_remap_(true), in every untilize init). Nothing turns it off, as
/// in LLK 1.0, whose kernels run with it on after any untilize.
inline __attribute__((always_inline)) void copy_enable_dest_remap()
{
    if (!copy_dest_remap_on)
    {
        // No Dest access may be in flight while the mode changes (1.0: tensix_sync and no section held by pack).
        hal::sync::wait::stall<StallTarget::Config, StallCondition::MathIdle | StallCondition::SfpuIdle | StallCondition::PackerIdle>();
        cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::DestAccessCfg::remap_addrs, cfg::Sec::S0, 1>(), cfg::set<cfg::DestAccessCfg::swizzle_32b, cfg::Sec::S0, 1>());
        copy_dest_remap_on = true;
    }
}

/// One face, SrcA rows 16 f .., to its Dest row: two eight-row MOVA2Ds with the rows as immediates (the counters stay 0).
template <std::uint32_t Face, std::uint32_t DestRow>
inline __attribute__((always_inline)) void copy_untilize_face()
{
    constexpr std::uint32_t src_row = Face * max_face_rows;
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row = src_row, .destination_row = DestRow, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::Eight}>();
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row     = src_row + rows_per_fpu_op,
        .destination_row = DestRow + rows_per_fpu_op,
        .address_mode   = addr_mod_hold,
        .number_of_rows = hal::move::rows::Eight}>();
}

/// Tile t from SrcA (one whole tile, faces 0..3 in rows 0..63) to the untilize layout, then SrcA back to the unpacker.
template <std::uint32_t Tile>
inline __attribute__((always_inline)) void copy_untilize_tile()
{
    using namespace hal::counters::rwc;
    copy_untilize_face<0, copy_untilize_face_row(Tile, 0)>();
    copy_untilize_face<1, copy_untilize_face_row(Tile, 1)>();
    copy_untilize_face<2, copy_untilize_face_row(Tile, 2)>();
    copy_untilize_face<3, copy_untilize_face_row(Tile, 3)>();
    set<MathCounter {.src_a = Set(0), .dest = Set(0), .flip = Src::A}>();
}

template <std::uint32_t... Tiles>
inline __attribute__((always_inline)) void copy_untilize_tiles(std::integer_sequence<std::uint32_t, Tiles...>)
{
    (copy_untilize_tile<Tiles>(), ...);
}

constexpr std::uint32_t copy_src_zero_flag(const copy_params& params)
{
    if (params.row_major || params.transpose)
    {
        return src_zero_flag_disabled(params.src_a_format, params.src_a_format) ? 1u : 0u;
    }
    return params.src_a_format == DataFormat::Fp8_e4m3 || params.src_a_format == DataFormat::Lf8 ? 0u : 1u;
}

/// Programs the math thread for P: Dest mode and ALU formats (math_common.h), the address modifiers execute's
/// instructions name, the row counters. Straight to Dest the FPU moves no data: the instructions are the ZEROACCs.
template <copy_params P>
inline __attribute__((always_inline)) void copy_configure()
{
    static_assert(P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows, "32x32 tiles only, for now");
    static_assert(!(P.to_dest && P.transpose) || P.dest_fp32, "the in-Dest transpose is for 32-bit Dest tiles");
    static_assert(!P.tilize || (!P.to_dest && !P.transpose), "tilize goes through SrcA, not transposed");
    static_assert(!P.add_zero || (!P.to_dest && !P.transpose && !P.tilize && P.dest_fp32), "SrcA + 0: a plain copy through SrcA into a 32-bit Dest");
    static_assert(!P.untilize || (!P.to_dest && !P.transpose && !P.tilize && !P.dest_fp32 && P.tiles >= 2 && P.tiles <= 4),
                  "untilize: 2..4 tiles through SrcA into a 16-bit Dest, plain");
    // Dest mode, ALU format baseline, implied SrcA format, Src bank release (the math side of hw_configure) and the
    // Src zero flag, copy's own (copy_src_zero_flag: 1.0's copy_init). SrcB is unused, but as tilize's scratch
    // (copy_tilize_tile). Every later FPU op's configure writes its own flag, so nothing leaks past the copy.
    configure_math_formats<P.dest_fp32, P.src_a_format, P.src_a_format, copy_src_zero_flag(P)>();
    if constexpr (P.dest_remap)
    {
        copy_enable_dest_remap(); // the first call of the launch only (copy_dest_remap_on)
    }
    if constexpr (!P.to_dest)
    {
        // Address modifiers: on by eight rows between a transfer's MOVA2Ds (ELWADDs: SrcB too), back to 0 after its last.
        if constexpr (P.add_zero)
        {
            set_addr_mod<copy_next_rows, counter_next_fpu_op, counter_next_fpu_op, counter_next_fpu_op>();
            set_addr_mod<copy_rows_done, counter_clear, counter_clear, counter_clear>();
        }
        else
        {
            set_addr_mod<copy_next_rows, counter_next_fpu_op, counter_stay, counter_next_fpu_op>();
            set_addr_mod<copy_rows_done, counter_clear, counter_stay, counter_clear>();
        }
        if constexpr (P.tilize)
        {
            // The interleaved rows (copy_tilize_tile): SrcB on by one row, Dest by two; and the slot that moves nothing.
            set_addr_mod<copy_tilize_next_row, counter_stay, counter_step {1, 0, 0}, counter_step {2, 0, 0}>();
            set_hold_addr_mod();
        }
        reset_math_counters();
    }
    else
    {
        // The face ZEROACCs apply their address modifier and take their Dest half from the Dest row counter: the
        // slot that moves nothing, and the counters at 0.
        set_hold_addr_mod();
        if constexpr (P.transpose)
        {
            // The in-Dest transpose's moves (copy_transpose_in_dest).
            set_addr_mod<copy_tr_next_face, counter_stay, counter_stay, counter_step {max_face_rows, 0, 0}>();
            set_addr_mod<copy_tr_next_face_ab, counter_step {max_face_rows, 0, 0}, counter_stay, counter_step {max_face_rows, 0, 0}>();
            set_addr_mod<copy_tr_counters_done, counter_clear, counter_stay, counter_clear>();
        }
        reset_math_counters();
    }
}

// ---- execute --------------------------------------------------------------------------------------------------------

/// One ELWADD of eight rows, SrcA + SrcB into Dest (overwrite), then address modifier Slot.
template <std::uint8_t Slot, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline __attribute__((always_inline)) void copy_add_rows()
{
    hal::fpu::run<hal::fpu::Elementwise {
        .operation        = hal::fpu::ElementwiseOperation::Add,
        .broadcast        = hal::fpu::SrcBBroadcast::None,
        .dest_write       = hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = Slot,
        .dest_row_offset  = 0, // the row comes from the Dest offset and counter
        .release          = Release}>();
}

/// A plain copy into a 32-bit Dest (P.add_zero): the tile as SrcA + 0, eight ELWADDs of eight rows against the cleared
/// SrcB bank unpacker 1 hands over with each tile (unpack.h, unpack_give_src_b_bank), then both banks back. This is
/// 1.0's datacopy with fp32 Dest (eltwise_unary_configure_mop: ELWADD, SrcB zeroed by the unpacker), and not MOVA2D,
/// because on silicon the two differ (coordinator decision P2-DN1, U04b): the FPU add flushes exponent-0 SrcA datums
/// (denormals, -0.0 to +0.0), and with the Src zero flag set (copy_src_zero_flag) it changes the smallest normals
/// (SrcB's 0 is read with the zero flag disabled); MOVA2D with the flag set keeps all of them. ttsim models neither.
/// Every normal value above that is exact both ways (TF32 SrcA into FP32 Dest).
template <copy_params P>
inline __attribute__((always_inline)) void copy_through_fpu()
{
    using namespace hal::counters::rwc;
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_next_rows>();
    copy_add_rows<copy_rows_done>();
    set<MathCounter {.src_a = Set(0), .src_b = Set(0), .dest = Set(0), .flip = Src::A | Src::B}>();
}

/// Through SrcA: each tile from its SrcA bank to Dest, then the bank back to the unpacker.
template <copy_params P>
inline __attribute__((always_inline)) void copy_through_src(std::uint32_t dest_row)
{
    using namespace hal::counters::rwc;
    constexpr auto release_src_a = MathCounter {.src_a = Set(0), .dest = Set(0), .flip = Src::A};
    if constexpr (P.untilize)
    {
        set_math_dest_row(dest_row); // the layout's rows are immediates from acc's first row
        copy_untilize_tiles(std::make_integer_sequence<std::uint32_t, P.tiles> {});
        return;
    }
    for (std::uint32_t tile = 0; tile < P.tiles; tile++)
    {
        set_math_dest_tile<P>(dest_row, tile);
        if constexpr (P.tilize)
        {
            copy_tilize_tile<P>(); // gives SrcA and SrcB back itself
        }
        else if constexpr (P.add_zero)
        {
            copy_through_fpu<P>(); // gives SrcA and SrcB back itself
        }
        else if constexpr (!P.transpose)
        {
            // The whole tile in one transfer: 64 rows, eight MOVA2Ds of eight rows.
            copy_move_rows<0, 0, hal::move::rows::faces<P.num_faces>()>();
            set<release_src_a>();
        }
        else
        {
            copy_move_face<P, 0>();
            copy_move_face<P, 1>();
            copy_move_face<P, 2>();
            copy_move_face<P, 3>();
            set<release_src_a>();
        }
    }
}

/// Straight to Dest, after the unpacker has written: marks every written face's rows as written (step 4 of the file
/// comment), through zero_dest_faces (math_common.h), which leaves the math Dest offset on the tensor's Dest half.
template <copy_params P>
inline __attribute__((always_inline)) void copy_clear_zero_flags(std::uint32_t dest_row)
{
    // Unpack to Dest is 32-bit only (resolver/copy.h).
    zero_dest_faces(dest_row, 0 /*first_face*/, P.tiles * P.num_faces, hal::dst::DestWidth::Bits32, hal::dst::ZeroFlagAction::ClearFlags);
}

/// Straight to Dest: the hand-off with the unpacker (steps 1 to 3 of the file comment; unpack.h,
/// unpack_dest_write_begin / unpack_dest_write_end).
inline __attribute__((always_inline)) void copy_to_dest_handoff(std::uint32_t dest_row)
{
    // 1. Math's earlier Dest writes are done: the math pipe posts MATH_DONE once math and SFPU are idle, and the
    //    RISC-V waits to see it and takes it back.
    hal::sync::wait::semaphore<StallTarget::Sync, SemaphoreCondition::WhileMaximum, math_done_sync>();
    hal::sync::wait::stall<StallTarget::Sync, StallCondition::MathIdle | StallCondition::SfpuIdle>();
    hal::sync::semaphore::post<hal::sync::Access::Tensix, math_done_sync>();
    while (hal::sync::semaphore::read<math_done_sync>() == 0)
    {
    }
    hal::sync::semaphore::get<hal::sync::Access::MMIO, math_done_sync>();

    // 2. Where to write.
    platform::mailbox::write(platform::mailbox::Thread::Unpack, dest_row);

    // 3. Math (and anything after it on this thread) waits until the unpacker has written every tile.
    constexpr StallTarget math_pipe = StallTarget::Math | StallTarget::Sfpu | StallTarget::Sync;
    hal::sync::wait::semaphore<math_pipe, SemaphoreCondition::WhileZero, unpack_to_dest_sync>();
    hal::sync::semaphore::get<hal::sync::Access::Tensix, unpack_to_dest_sync>();
}

/// Every tile of the call into Dest from dest_row (absolute).
template <copy_params P>
inline __attribute__((always_inline)) void copy_execute(std::uint32_t dest_row)
{
    if constexpr (P.to_dest)
    {
        copy_to_dest_handoff(dest_row);
        copy_clear_zero_flags<P>(dest_row);
        if constexpr (P.transpose)
        {
            for (std::uint32_t tile = 0; tile < P.tiles; tile++)
            {
                copy_transpose_in_dest<P>(dest_row + tile * dest_rows_per_tile(P));
            }
        }
    }
    else
    {
        copy_through_src<P>(dest_row);
    }
}

// ---- per-thread entry -----------------------------------------------------------------------------------------------

/// The math thread's part of a Compute API copy: configure, then every tile into Dest from dest_row. counts is the
/// run-time side of the Plan's Work, an empty object: copy takes no run-time size.
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void copy(const WorkCounts<Pl.work>&, std::uint32_t dest_row)
{
    static_assert(On == Thread::Math, "the FPU is driven from the math thread");
    static_assert(
        Pl.work.rows_from == CountSource::Fixed && Pl.work.cols_from == CountSource::Fixed && Pl.work.k_from == CountSource::Fixed,
        "copy takes no run-time size: every count of its Work is compile time");
    constexpr copy_params params = copy_params_from(Pl);
    if constexpr (runs_on<On>)
    {
        copy_configure<params>();
        copy_execute<params>(dest_row);
    }
}

} // namespace llk::llk_lib
