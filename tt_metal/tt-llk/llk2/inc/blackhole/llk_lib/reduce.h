// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, math thread, reduce on Blackhole: a row max or row sum. Written only in HAL calls
// (tt_llk_blackhole/llk_lib/hal/), except where noted. The FPU's part of a Compute API reduce; the unpackers' part is
// unpack.h (resolver/reduce.h has the walk). The shape of an op: llk_lib/thread.h.
//
//   reduce_params              one struct; reduce_configure and reduce_execute take the same one
//   reduce_params_from(Plan)   fills it from the Resolver's Plan
//   reduce_configure<P>()      Dest mode and ALU formats, the address modifiers, the replay of one input tile's pools
//                              (no MOP: execute plays the replay itself, math_common.h)
//   reduce_execute<P>(dest_row, folded)
//                              every output tile, from Dest row dest_row: pool its tile row of inputs, then transpose
//                              the result into column 0. folded is the input tiles of each output tile: a ct or, for
//                              a row length known only at run time, an rt (resolver/work_counts.h)
//   reduce_product_execute<P>(dest_row)
//                              after the product of a sum in a 32-bit Dest: clears what it left outside column 0
//   reduce<On, Plan>(counts, dest_row)
//                              the per-thread call the Compute API makes: configures and executes, only when this
//                              build is for thread On (the math thread). counts (WorkCounts) is the run-time side of the
//                              Plan's Work
//
// How one output tile is computed. The unpacker writes each input tile to a SrcA bank with every face transposed, so
// SrcA column j of face f is row j of the input's face f. A pool (GMPOOL for max, GAPOOL for sum) folds the 16 rows of
// one SrcA face into one 16-datum Dest row, combining it with what that row holds (max, or +=):
//   faces 0, 1 (tile rows 0..15)   -> Dest row 0 of the output tile
//   faces 2, 3 (tile rows 16..31)  -> Dest row reduce_bottom_row (16: face 1's row 0)
// so after all N input tiles of the tile row, Dest row 0 datum j is the reduction of tile row j, and row 16 datum j
// that of tile row 16 + j. GMPOOL takes each datum times 2^(exponent of the scaler, SrcB row 0), GAPOOL is
// SrcB row 0 times the face: with a 1.0 scaler, a plain max or sum. The scaler's bank is held for the whole tile row
// and released after it; each data bank is released by the tile's last pool.
//
// Then each pooled row becomes column 0 of its face: Dest row -> SrcB row 16 (MOVD2B), TRNSPSRCB (transposes SrcB
// rows 16..31), SrcB rows 16..31 -> Dest rows (MOVB2D, 4 x 4 rows):
//   Dest row 0  -> face 0 column 0 (tile rows 0..15)
//   Dest row 16 -> face 2 column 0 (tile rows 16..31)
// Before each MOVD2B, ZEROSRC clears the SrcB bank (the scaler is no longer needed), so the other 15 columns come out
// 0; faces 1 and 3 are marked zero (ZEROACC) after. The tile is then column 0 and every other datum 0, so pack needs
// no reduce mask. The moves run with the Src zero flag disabled, so a datum whose low byte is 0 is not flushed to 0
// on the way.
//
// A 32-bit Dest. The pools write FP32 rows. The moves take a datum in the implied Src format, which for MOVD2B /
// MOVB2D is the format of the SrcB bank, i.e. the scaler's register format (unpack_dst_format of the scaler's CB in
// tt-metal: BF16 for a BF16 scaler, TF32 for a Float32 one). So a pooled max of FP32 data with a BF16 scaler keeps its
// top 16 bits (towards zero), with a Float32 scaler its top 19. This is LLK 1.0's reduce_tile (_llk_math_reduce_
// REDUCE_ROW MAX, which leaves the implied format on), bit for bit on the board and on ttsim (llk-regen TI-11). Not
// _llk_math_reduce_block_max_row_ (experimental, SDPA), which sets SrcA's format to TF32 around the moves for FP32:
// no model kernel calls it.
// A sum is never pooled in a 32-bit Dest (the low 16 bits cannot follow in a second trip: with a 32-bit Dest,
// MOVB2D's low-half form overwrites the whole datum; measured on the board).
//
// So a sum in a 32-bit Dest is not pooled (P.by_product; resolver/reduce.h): the Plan is matmul's, in times the
// scaler tile transposed, and matmul (llk_lib/matmul.h) runs it: MVMUL adds the products up in Dest at its full
// width, in column 0 directly. A seed is acc's contents as they are (matmul adds into Dest). The scaler's transpose
// has ones in column 16 too (face 2's row 0), so the product leaves the same sums there: reduce_product_execute marks
// faces 1 and 3 zero, as the pooled form does.
//
// Seeds (P.accumulate). Without one, faces 0 and 1 (the two pooled rows' faces) are first marked undefined (ZEROACC), which a pool reads as its identity:
// -infinity for GMPOOL, 0 for GAPOOL. With one, acc already holds a previous result (column 0 of faces 0 and 2) moved
// into the pooled rows: a copy<copy_modifiers{.transpose = true}> of it puts face 0's column 0 in Dest row 0 and face
// 2's in row 16 (face 2 -> face 1), exactly where the pools fold.
//
// Ported from: _llk_math_reduce_block_max_row_ (experimental/llk_math_reduce_custom.h: the pools, the transpose
// through SrcB, _configure_preserve_zero_flag_state_; not its TF32 SrcA format around the moves, see above), the sequence SDPA 1.0's
// reduce_block_max_row_runtime runs, extended to GAPOOL for the sum. Differs from it in one place: SDPA 1.0 seeds
// with copy_tile_custom (a within-face transpose), which puts face 2's column into row 32; here the bottom face row
// pools into row 16, to take the plain transposed copy.
//
// Departures from the shape (llk_lib/thread.h), and why:
//   - execute writes ALU config per output tile: the Src zero flag off for the moves and back. The pools and the
//     moves of one tile need different values, so the writes are inside the call's work. They follow the last pool
//     and the last move with no wait for the FPU ("Pooled rows to column 0" in reduce_execute has the reason and the
//     test).
//   - a sum in a 32-bit Dest has no configure of its own: matmul's configure and execute run its Plan.
//
// Scalar (P.scalar; resolver/reduce.h, extension llk2.ext.reduce_scalar), ported from tt-llk's
// _llk_math_reduce_<REDUCE_SCALAR>, which LLK 1.0's reduce_tile runs once per input tile. First faces 0, 1, 2 of the
// output tile are marked zero: row 0 (where the folds add up), the scratch row 16 (face 1's row 0) and the source of
// zero rows. Then for every input tile, in L1 order: its four faces pool into the scratch row (scaler held in SrcB,
// the data bank kept by the last pool), and reduce_scalar_fold folds that row's 16 partial sums into datum [0, 0]
// (1.0 pools into row 4 and folds the same way; here the scaler's rows 1..3 are zeroed, so the result is clean
// without a pack mask):
//   1. the scaler's row 0 (SrcB row 0) is saved in Dest (row 48, face 3)
//   2. SrcB rows 0..3 and 16..31 <- zero rows (face 2); SrcB row 16 <- the scratch row (the partials); TRNSPSRCB:
//      SrcB rows 16..31 hold the partials in column 0, 0 elsewhere
//   3. MOVB2A: SrcA rows 0..15 <- SrcB rows 16..31 (the tile's data bank, as 1.0 does)
//   4. SrcB row 0 <- the saved scaler row (rows 1..3 stay 0 for the next tiles)
//   5. one pool, every fidelity phase: Dest row r (r < 4, GAPOOL's four rows) += SrcB row r x SrcA: row 0 column 0
//      adds the scaler times the sum of the partials, every other datum 0; the data bank goes back to the unpacker
//      (and the scaler's after the last tile)
//   6. the scratch face marked zero again
// At the end faces 2 and 3 are marked zero. Partials are cut once per tile, the per-tile sums add up in FP32 in Dest:
// bit for bit 1.0's result. The moves run in the implied format (the scaler's register format), as the pooled rows'
// moves do and as 1.0's do: with a BF16 scaler each tile's partials make one trip at 16 bits.
// Every ZEROACC in this file is a face's (no single-row ZEROACC: ttsim has no 32-bit single-row clear, clear_mode 4).
//
// Not HAL: MOVB2A (platform/move.h).

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/dst.h"
#include "hal/fpu.h"
#include "hal/move.h"
#include "hal/replay.h"
#include "hal/src.h"
#include "hal/tensix_counters.h"
#include "llk_lib/math_common.h" // configure_math_formats, set_addr_mod, dest_half_first_row, the replay slots
#include "llk_lib/matmul.h"      // a sum in a 32-bit Dest is matmul's Plan
#include "llk_lib/platform/move.h" // MOVB2A (the scalar form)
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/reduce_function.h"
#include "resolver/work_counts.h"

namespace llk::llk_lib
{

namespace cfg = hal::cfg;

// ---- parameters -----------------------------------------------------------------------------------------------------

/// Parameters of reduce on the math thread. configure and execute take the same struct.
struct reduce_params
{
    std::uint32_t face_r_dim;    ///< rows per face
    std::uint32_t num_faces;     ///< faces per tile
    std::uint32_t tile_rows;     ///< output tiles (one per tile row of the input)
    std::uint32_t k_tiles;       ///< input tiles folded into each output tile (the tile row's length)
    ReduceKind kind;             ///< max (GMPOOL) or sum (GAPOOL)
    bool accumulate;             ///< acc holds a seed in the pooled rows; do not clear them first
    std::uint32_t math_fidelity; ///< ckernel::MathFidelity value: 0 LoFi, 2..4 HiFi2..4 (sum only; max has one phase)
    bool dest_fp32;              ///< 32-bit Dest mode
    DataFormat src_a_format;     ///< the data's register format
    DataFormat src_b_format;     ///< the scaler's register format
    bool by_product;             ///< a sum in a 32-bit Dest: matmul runs the Plan, and this file only clears faces 1 and 3
    bool scalar;                 ///< every datum into datum [0, 0] (the scalar form above)
};

/// The Plan of a reduce as math parameters.
constexpr reduce_params reduce_params_from(const Plan& plan)
{
    return {
        .face_r_dim    = plan.work.face_r_dim,
        .num_faces     = plan.work.num_faces,
        .tile_rows     = plan.work.tile_rows,
        .k_tiles       = plan.work.k_tiles,
        .kind          = plan.math.reduce,
        .accumulate    = plan.math.accumulate,
        .math_fidelity = plan.math.math_fidelity,
        .dest_fp32     = plan.math.dest_fp32,
        .src_a_format  = plan.in0.writes,
        .src_b_format  = plan.in1.writes,
        .by_product    = plan.math.by_product,
        .scalar        = plan.math.reduce_scalar,
    };
}

// ---- constants and helpers ------------------------------------------------------------------------------------------

inline constexpr std::uint32_t reduce_top_row            = 0;             ///< the Dest row faces 0 and 1 pool into
inline constexpr std::uint32_t reduce_bottom_row         = max_face_rows; ///< the Dest row faces 2 and 3 pool into (face 1's row 0)
inline constexpr std::uint32_t reduce_srcb_transpose_row = 16;            ///< TRNSPSRCB transposes SrcB rows 16..31 (the instruction's own rows)
inline constexpr std::uint32_t reduce_rows_per_movb2d    = 4;             ///< MOVB2D's four-row form
inline constexpr std::uint32_t reduce_replay_slots       = matmul_replay_start - reduce_replay_start; ///< 16: what is below matmul's tile

// The address modifier slots the replay and the moves use.
inline constexpr std::uint8_t reduce_next_phase = 0; ///< nothing moves but the fidelity phase: the next phase of a sum's pool
inline constexpr std::uint8_t reduce_next_face  = 1; ///< SrcA on by one face; the fidelity phase back to 0
inline constexpr std::uint8_t reduce_tile_end   = 2; ///< SrcA back to row 0; the fidelity phase back to 0

// The moves and ZEROACCs address their rows themselves and name addr_mod_hold (math_common.h). ZEROACC applies its
// address modifier too: with reduce_next_phase it would leave the next tile's pools on a later fidelity phase (a sum
// of 0).

/// The width a ZEROACC of P's Dest rows takes.
constexpr hal::dst::DestWidth reduce_dest_width(const reduce_params& params)
{
    return params.dest_fp32 ? hal::dst::DestWidth::Bits32 : hal::dst::DestWidth::Bits16;
}

/// Fidelity phases one pool runs: the kernel's for a sum (LoFi: one), one for max (no multiply).
constexpr std::uint32_t reduce_phases(const reduce_params& params)
{
    return params.kind == ReduceKind::Sum && params.math_fidelity != 0 ? params.math_fidelity : 1;
}

/// The fidelity step after the last phase of a pool: the 2-bit phase counter wraps back to 0 (RWCs.md: uint2_t).
constexpr std::uint32_t reduce_phase_wrap(const reduce_params& params)
{
    constexpr std::uint32_t phase_count = 4; // the fidelity phase counter is 2 bits
    return (phase_count - (reduce_phases(params) - 1)) % phase_count;
}

/// Replay slots one input tile takes: one pool per face and phase.
constexpr std::uint32_t reduce_ops_per_tile(const reduce_params& params)
{
    return params.num_faces * reduce_phases(params);
}

/// The replay slots of one input tile: its pools.
constexpr hal::replay::BufferRange reduce_tile_replay(const reduce_params& params)
{
    return {reduce_replay_start, reduce_ops_per_tile(params)};
}

/// The Dest row (from the output tile's first row) face f pools into: the scratch row (face 1's row 0) for every face
/// of a scalar reduce.
constexpr std::uint32_t reduce_pool_row(const reduce_params& params, std::uint32_t face)
{
    return (params.scalar || face >= faces_per_face_row) ? reduce_bottom_row : reduce_top_row;
}

/// One pool of P into Dest row Row, then the counters move by address modifier AddrMod; Release hands a Src bank back.
template <reduce_params P, std::uint32_t Row, std::uint8_t AddrMod, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline __attribute__((always_inline)) void reduce_pool()
{
    constexpr auto function = P.kind == ReduceKind::Max ? hal::fpu::PoolFunction::Maximum : hal::fpu::PoolFunction::Sum;
    hal::fpu::run<hal::fpu::Pool {.function = function, .address_modifier = AddrMod, .dest_row_offset = Row, .release = Release}>();
}

/// Face F of one input tile: every fidelity phase, then on to the next face (the last face releases the data bank).
template <reduce_params P, std::uint32_t F>
inline __attribute__((always_inline)) void reduce_pool_face()
{
    for (std::uint32_t phase = 0; phase + 1 < reduce_phases(P); phase++)
    {
        reduce_pool<P, reduce_pool_row(P, F), reduce_next_phase>();
    }
    if constexpr (F + 1 < P.num_faces)
    {
        reduce_pool<P, reduce_pool_row(P, F), reduce_next_face>();
    }
    else
    {
        // A scalar reduce releases each data bank itself, and keeps the last one (reduce_scalar_execute).
        constexpr auto release = P.scalar ? hal::fpu::SourceRelease::None : hal::fpu::SourceRelease::SrcA;
        reduce_pool<P, reduce_pool_row(P, F), reduce_tile_end, release>();
    }
}

// ---- configure ------------------------------------------------------------------------------------------------------

/// Programs the math thread for P: Dest mode and ALU formats (math_common.h), the address modifiers, the replay of
/// one input tile.
template <reduce_params P>
inline __attribute__((always_inline)) void reduce_configure()
{
    static_assert(
        P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows, "32x32 tiles only, for now: the pooled rows and moves assume four 16-row faces");
    static_assert(P.kind == ReduceKind::Max || P.kind == ReduceKind::Sum, "reduce is max or sum");
    static_assert(reduce_ops_per_tile(P) <= reduce_replay_slots, "one input tile's pools must fit reduce's 16 replay slots");

    configure_math_formats<P.dest_fp32, P.src_a_format, P.src_b_format>();

    // Address modifiers (counter_step: math_common.h). The pools read SrcA from the counter (one face per 16 rows) and
    // SrcB row 0; Dest rows come from the instructions, so only SrcA and the fidelity phase move.
    constexpr counter_step next_face {.incr = max_face_rows};
    set_addr_mod<reduce_next_phase, counter_stay, counter_stay, counter_stay, 1 /* FidelityIncr */>();
    set_addr_mod<reduce_next_face, next_face, counter_stay, counter_stay, reduce_phase_wrap(P)>();
    set_addr_mod<reduce_tile_end, counter_clear, counter_stay, counter_stay, reduce_phase_wrap(P)>();
    set_hold_addr_mod();

    // One input tile: faces 0, 1 into the top row, 2, 3 into the bottom row; the last pool releases the data bank.
    constexpr hal::replay::BufferRange tile_replay = reduce_tile_replay(P);
    math_forget_configuration(); // replay slots change (math_common.h)
    hal::replay::record<tile_replay>(
        []
        {
            reduce_pool_face<P, 0>();
            reduce_pool_face<P, 1>();
            reduce_pool_face<P, 2>();
            reduce_pool_face<P, 3>();
        });

    reset_math_counters();
}

// ---- execute --------------------------------------------------------------------------------------------------------

/// Writes the Src zero-flag disable bit (1: keep every datum on a move).
template <std::uint32_t Disabled>
inline __attribute__((always_inline)) void reduce_set_src_zero_flag()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Zero_Flag_disabled_src, cfg::Sec::S0, Disabled>();
}

/// One MOVB2D of the transposed SrcB rows back to Dest: four rows, the Quarter-th four of face Face's 16.
template <std::uint32_t Face, std::uint32_t Quarter>
inline __attribute__((always_inline)) void reduce_rows_back()
{
    using hal::move::Dst;
    using hal::move::SrcB;
    hal::move::run<hal::move::Transfer<SrcB, Dst> {
        .source_row      = reduce_srcb_transpose_row + Quarter * reduce_rows_per_movb2d,
        .destination_row = Face * max_face_rows + Quarter * reduce_rows_per_movb2d,
        .address_mode    = addr_mod_hold,
        .number_of_rows  = hal::move::rows::Four}>();
}

/// Pooled Dest row Row (from the output tile's first row) to column 0 of face Face: through SrcB rows 16..31,
/// transposed. The SrcB bank is cleared first, so the face's other columns come out 0.
template <std::uint32_t Row, std::uint32_t Face>
inline __attribute__((always_inline)) void reduce_row_to_column()
{
    using hal::move::Dst;
    using hal::move::SrcB;
    static_assert(max_face_rows == 4 * reduce_rows_per_movb2d, "a face goes back in four MOVB2Ds of four rows");
    hal::src<hal::SrcB>.fill<hal::src_ops::BankScope::Current, hal::src_ops::BankOwner::Math, hal::src_ops::Fill::Zero>();
    hal::move::run<hal::move::Transfer<Dst, SrcB> {
        .source_row = Row, .destination_row = reduce_srcb_transpose_row, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::One}>();
    hal::src<hal::SrcB>.transpose();
    reduce_rows_back<Face, 0>();
    reduce_rows_back<Face, 1>();
    reduce_rows_back<Face, 2>();
    reduce_rows_back<Face, 3>();
}

/// Marks Dest face `face` of the output tile at Dest row tile_row (absolute) zero (zero_dest_faces, math_common.h),
/// and puts the math Dest offset back on the tile.
template <reduce_params P>
inline __attribute__((always_inline)) void reduce_zero_face(std::uint32_t tile_row, std::uint32_t face)
{
    zero_dest_faces(tile_row, face, 1 /*faces*/, reduce_dest_width(P));
    set_math_dest_row(tile_row);
}

/// Every output tile: pool its input tiles, then move the pooled rows into column 0. dest_row is the absolute Dest
/// row the acc tensor starts at (compute_api/dest.h). folded: the input tiles of each output tile, a ct
/// (P.k_tiles) or, for a row length known only at run time, an rt of at most that (resolver/work_counts.h).
template <reduce_params P, class Folded, ctrt<Folded, std::uint32_t> = 0>
inline __attribute__((always_inline)) void reduce_execute(std::uint32_t dest_row, const Folded& folded)
{
    using namespace hal::counters::rwc;
    // The Src zero-flag rule, as configure_math_formats applies it.
    constexpr std::uint32_t default_zero_flag = src_zero_flag_disabled(P.src_a_format, P.src_b_format) ? 1u : 0u;
    constexpr std::uint32_t keep_every_datum  = 1;
    constexpr auto release_scaler             = MathCounter {.src_a = Set(0), .src_b = Set(0), .dest = Set(0), .flip = Src::B, .clear_fidelity = true};
    if constexpr (wrapper::is_rt_v<Folded>)
    {
        LLK_ASSERT(wrapper::value(folded) >= 1 && wrapper::value(folded) <= P.k_tiles, "a run-time row length is outside 1..its bound");
    }

    for (std::uint32_t tile = 0; tile < P.tile_rows; tile++)
    {
        const std::uint32_t tile_row = dest_row + tile * dest_rows_per_tile(P);
        set_math_dest_row(tile_row);
        if constexpr (!P.accumulate)
        {
            // The pools' identity in the two rows they fold into (-inf for max, 0 for sum): faces 0 and 1 (rows 0..15,
            // 16..31) marked zero, a face's ZEROACC each (see the file comment). The moves rewrite face 0 whole and
            // faces 1 and 3 are marked zero again after.
            reduce_zero_face<P>(tile_row, 0);
            reduce_zero_face<P>(tile_row, 1);
        }
        for (std::uint32_t k = 0; k < wrapper::value(folded); k++)
        {
            // One input tile: every pool of every fidelity phase is in the replay, so it plays once.
            hal::replay::run<reduce_tile_replay(P)>();
        }

        // Pooled rows to column 0, then the scaler's bank back to the unpacker and faces 1, 3 to zero.
        // The two flag writes follow the last pool and the last MOVB2D with no wait for the FPU. Who reads the flag
        // (tt-isa-documentation, the functional models): MOVB2D does; GMPOOL and MOVD2B do not; GAPOOL's model is
        // MVMUL's, which does. No wait is needed: an FPU instruction takes its config when it leaves the Wait Gate
        // (the SFPI compiler's instruction table: "latches at the math pop"), and with reduce's formats
        // (8-bit-exponent floats) the flag changes no result. Measured on the board
        // (tests/python_tests/test_llk2_reduce_zero_flag_probe.py): this sequence packs the same bits as one that
        // waits for the FPU in front of each write, and as one with the flag set through the pools or clear through
        // the moves.
        reduce_set_src_zero_flag<keep_every_datum>();
        reduce_row_to_column<reduce_top_row, 0>();
        reduce_row_to_column<reduce_bottom_row, 2>();
        reduce_set_src_zero_flag<default_zero_flag>();
        set<release_scaler>();
        reduce_zero_face<P>(tile_row, 1);
        reduce_zero_face<P>(tile_row, 3);
    }
}

/// Moves Dest rows to SrcB: Rows rows from Dest row SrcRow (from the output tile's first row) to SrcB row DstRow.
template <std::uint32_t SrcRow, std::uint32_t DstRow, hal::move::RowCount Rows>
inline __attribute__((always_inline)) void reduce_dest_to_srcb()
{
    hal::move::run<hal::move::Transfer<hal::move::Dst, hal::move::SrcB> {
        .source_row = SrcRow, .destination_row = DstRow, .address_mode = addr_mod_hold, .number_of_rows = Rows}>();
}

inline constexpr std::uint32_t reduce_scalar_scratch_face = 1;                 ///< the face whose row 0 one input tile pools into
inline constexpr std::uint32_t reduce_scalar_zero_face    = 2;                 ///< the face marked zero as a source of zero rows
inline constexpr std::uint32_t reduce_scalar_scaler_save  = 3 * max_face_rows; ///< the Dest row the scaler's row 0 waits in (face 3's row 0)

/// A scalar reduce, after one input tile's pools (into Dest row reduce_bottom_row, face 1's row 0): its 16 partial
/// sums folded into datum [0, 0], added to what row 0 holds (steps 1 to 7 of the file comment). Math holds the
/// scaler's bank and this tile's data bank; the fold releases the data bank, and the scaler's bank too after the
/// last tile (Last).
template <reduce_params P, bool Last>
inline __attribute__((always_inline)) void reduce_scalar_fold(std::uint32_t tile_row)
{
    using namespace hal::counters::rwc;
    constexpr std::uint32_t default_zero_flag = src_zero_flag_disabled(P.src_a_format, P.src_b_format) ? 1u : 0u;
    constexpr std::uint32_t keep_every_datum  = 1;
    constexpr auto release_data = MathCounter {.src_a = Set(0), .flip = Src::A};
    constexpr auto release_both = MathCounter {.src_a = Set(0), .src_b = Set(0), .dest = Set(0), .flip = Src::A | Src::B, .clear_fidelity = true};
    constexpr std::uint32_t scratch_row = reduce_scalar_scratch_face * max_face_rows;
    constexpr std::uint32_t zero_rows   = reduce_scalar_zero_face * max_face_rows;
    static_assert(scratch_row == reduce_pool_row(P, 0), "a scalar reduce pools into the scratch face's row 0");

    reduce_set_src_zero_flag<keep_every_datum>();
    // 1. the scaler's row 0 to Dest.
    hal::move::run<hal::move::Transfer<hal::move::SrcB, hal::move::Dst> {
        .source_row = 0, .destination_row = reduce_scalar_scaler_save, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::One}>();
    // 2. SrcB rows 0..3 and 16..31 to 0, the partials to row 16, transposed into column 0.
    // Four rows per MOVD2B, each naming its rows (a longer transfer would step through the hold address modifier).
    reduce_dest_to_srcb<zero_rows, 0, hal::move::rows::Four>();
    reduce_dest_to_srcb<zero_rows + 0, reduce_srcb_transpose_row + 0, hal::move::rows::Four>();
    reduce_dest_to_srcb<zero_rows + 4, reduce_srcb_transpose_row + 4, hal::move::rows::Four>();
    reduce_dest_to_srcb<zero_rows + 8, reduce_srcb_transpose_row + 8, hal::move::rows::Four>();
    reduce_dest_to_srcb<zero_rows + 12, reduce_srcb_transpose_row + 12, hal::move::rows::Four>();
    reduce_dest_to_srcb<scratch_row, reduce_srcb_transpose_row, hal::move::rows::One>();
    hal::src<hal::SrcB>.transpose();
    // 3. column 0 of SrcB rows 16..31 to SrcA rows 0..15 (this tile's data bank, as 1.0 does).
    platform::move_srcb_to_srca_four_rows<0, reduce_srcb_transpose_row + 0, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<4, reduce_srcb_transpose_row + 4, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<8, reduce_srcb_transpose_row + 8, addr_mod_hold>();
    platform::move_srcb_to_srca_four_rows<12, reduce_srcb_transpose_row + 12, addr_mod_hold>();
    // 4. the scaler's row 0 back (rows 1..3 stay 0: the next tile's pools write 0 to the scratch rows 17..19).
    reduce_dest_to_srcb<reduce_scalar_scaler_save, 0, hal::move::rows::One>();
    reduce_set_src_zero_flag<default_zero_flag>(); // the pools read the flag
    // 5. one pool of SrcA rows 0..15 (counters at 0: reduce_tile_end left them there), added into Dest row 0.
    for (std::uint32_t phase = 0; phase + 1 < reduce_phases(P); phase++)
    {
        reduce_pool<P, reduce_top_row, reduce_next_phase>();
    }
    reduce_pool<P, reduce_top_row, reduce_tile_end>();
    if constexpr (Last)
    {
        set<release_both>();
    }
    else
    {
        set<release_data>();
    }
    // 6. the scratch face back to the pools' identity for the next tile.
    reduce_zero_face<P>(tile_row, reduce_scalar_scratch_face);
}

/// A scalar reduce: every tile of the run pooled into the scratch row and folded into Dest row 0 of the one output
/// tile at Dest row dest_row (absolute), as LLK 1.0's reduce_tile<REDUCE_SCALAR> does per call; then every datum but
/// [0, 0] to 0.
template <reduce_params P>
inline __attribute__((always_inline)) void reduce_scalar_execute(std::uint32_t dest_row)
{
    static_assert(P.tile_rows == 1 && P.kind == ReduceKind::Sum && !P.accumulate, "a scalar reduce is a sum into one tile, with no seed");
    const std::uint32_t tile_row = dest_row;
    // The folds' identity in row 0, the pools' in the scratch row, and the zero rows the fold copies: faces 0, 1, 2
    // marked zero (a face's ZEROACC each: see the file comment).
    reduce_zero_face<P>(tile_row, 0);
    reduce_zero_face<P>(tile_row, reduce_scalar_scratch_face);
    reduce_zero_face<P>(tile_row, reduce_scalar_zero_face);
    for (std::uint32_t k = 0; k + 1 < P.k_tiles; k++)
    {
        hal::replay::run<reduce_tile_replay(P)>();
        reduce_scalar_fold<P, false>(tile_row);
    }
    hal::replay::run<reduce_tile_replay(P)>();
    reduce_scalar_fold<P, true>(tile_row);
    // The other faces to 0 (face 1 is already: the last fold cleared it).
    reduce_zero_face<P>(tile_row, 2);
    reduce_zero_face<P>(tile_row, 3);
}

/// Before the product of a sum by product with no seed: faces 0 and 2 of every output tile marked zero, so the
/// product (which adds into Dest) overwrites acc, as the Compute API says; faces 1 and 3 are cleared after.
template <reduce_params P>
inline __attribute__((always_inline)) void reduce_product_clear(std::uint32_t dest_row)
{
    set_hold_addr_mod();
    for (std::uint32_t tile = 0; tile < P.tile_rows; tile++)
    {
        const std::uint32_t tile_row = dest_row + tile * dest_rows_per_tile(P);
        reduce_zero_face<P>(tile_row, 0);
        reduce_zero_face<P>(tile_row, 2);
    }
}

/// After the product of a sum by product (matmul's, into the acc tensor at absolute Dest row dest_row): faces 1 and 3
/// of every output tile to zero, which leaves column 0 and every other datum 0.
template <reduce_params P>
inline __attribute__((always_inline)) void reduce_product_execute(std::uint32_t dest_row)
{
    set_hold_addr_mod();
    for (std::uint32_t tile = 0; tile < P.tile_rows; tile++)
    {
        const std::uint32_t tile_row = dest_row + tile * dest_rows_per_tile(P);
        reduce_zero_face<P>(tile_row, 1);
        reduce_zero_face<P>(tile_row, 3);
    }
}

// ---- per-thread entry -----------------------------------------------------------------------------------------------

/// The math thread's part of a Compute API reduce: configure, then every output tile into Dest from dest_row. counts
/// is the run-time side of the Plan's Work (an empty object when every count is compile time).
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void reduce(const WorkCounts<Pl.work>& counts, std::uint32_t dest_row)
{
    static_assert(On == Thread::Math, "the FPU is driven from the math thread");
    constexpr reduce_params params = reduce_params_from(Pl);
    if constexpr (params.by_product)
    {
        if constexpr (runs_on<On> && !params.accumulate)
        {
            reduce_product_clear<params>(dest_row);
        }
        matmul<On, Pl>(counts, dest_row);
        if constexpr (runs_on<On>)
        {
            reduce_product_execute<params>(dest_row);
        }
    }
    else if constexpr (params.scalar)
    {
        if constexpr (runs_on<On>)
        {
            reduce_configure<params>();
            reduce_scalar_execute<params>(dest_row);
        }
    }
    else if constexpr (runs_on<On>)
    {
        reduce_configure<params>();
        reduce_execute<params>(dest_row, plan_count<WorkCount::K, Pl.work.k_tiles>(counts));
    }
}

} // namespace llk::llk_lib
