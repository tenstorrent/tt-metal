// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// reduce (math half): each row of streamed tiles into one Dest tile, its row maxes or row sums in column 0.
//
//   reduce_params              max or sum, Dest mode, fidelity, the row's tile bound
//   reduce_params_from(Plan)
//   reduce_configure<P>()      Dest mode, address modifiers, the replay and the MOP that plays it per tile, Src
//                              zero flag, counters reset
//   reduce_execute<P>(...)     per row (run): the Dest tile, the MOP over the row's tiles; max: the transpose of the
//                              pooled rows into column 0; the held scaler's Src bank released
//   reduce<On, Pl>(...)        the entry: on the math thread, configure then execute
//
// Max, as 1.0's reduce_block_max_row (llk_math_reduce_custom.h, 32x32 tiles): per tile, GMPOOL faces 0 and 1 (SrcA
// transposed, so a column max is a row max) into Dest row 0, the Dest counter to row 32, GMPOOL faces 2 and 3 into
// row 32, release SrcA. Per row: MOVD2B row 0 to SrcB row 16, TRNSPSRCB, MOVB2D back as rows 0..15 (column 0 =
// the maxes of rows 0..15), the same for row 32, release SrcB (the scaler). A 32-bit Dest moves through SrcA's
// format forced to Tf32, as 1.0 does. The per-row moves are issued, not replayed (transpose_rows).
// Sum, as 1.0's reduce_tile REDUCE_ROW SUM (llk_math_reduce.h): 8 MVMULs per tile and fidelity phase, SrcB = in,
// SrcA = the transposed scaler; the in tile's bank is released per tile, the scaler's per row (1.0 unpacks both
// per tile; the products and their order are the same).
// Departure from the shape: a run-time row length is the MOP's outer count, written in execute.
// Not ported: tiles other than 32x32; column and scalar reduce.

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/work_counts.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct reduce_params
{
    bool max                    = false; // max (GMPOOL) or sum (MVMUL)
    bool dest_fp32              = false;
    std::uint32_t math_fidelity = 0;
    std::uint32_t tiles         = 1; // tiles per row: the MOP's outer count (the bound of a run-time count)
};

constexpr reduce_params reduce_params_from(const Plan& p)
{
    return reduce_params {p.math.reduce == ReduceOp::Max, p.math.dest_fp32, p.math.math_fidelity, p.walk.tiles_per_run};
}

namespace reduce_detail
{

using namespace ckernel;
using platform::counter_step;
using platform::dest_step;
using platform::math_addr_mod;

inline constexpr hal::replay::BufferRange max_replay {16, 2}; // the math thread's half (1.0's replay_buf_offset)
inline constexpr hal::replay::BufferRange sum_replay {16, 8};
inline constexpr std::uint32_t pool_pair = TT_OP_REPLAY(16, 2, 0, 0); // GMPOOL two faces

constexpr bool high_fidelity(const reduce_params& p)
{
    return !p.max && p.math_fidelity != 0;
}

constexpr std::uint32_t phases(const reduce_params& p)
{
    return high_fidelity(p) ? p.math_fidelity : 1;
}

inline __attribute__((always_inline)) void record_max()
{
    // Two faces pooled into one Dest row (SrcA on a face per GMPOOL, SrcB at the scaler's row 0).
    platform::issue<TT_OP_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0)>();
    platform::issue<TT_OP_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0)>();
}

// 1.0 records these 13 in its replay too and plays them per row; here they are issued directly. With Ivan's compiler
// (-mtt-tensix-optimize-replay) a REPLAY issued from code can land inside a replay the compiler generates for a
// repeated instruction run (rows unrolled), and a REPLAY loaded into the replay buffer is undefined (ttsim stops).
inline __attribute__((always_inline)) void transpose_rows()
{
    constexpr std::uint32_t row16 = p_movd2b::SRC_ROW16_OFFSET;
    // Row 0 -> SrcB row 16, transposed, back as Dest rows 0..15 (4 at a time, Dest += 4; the last one on to row 32).
    platform::issue<TT_OP_MOVD2B(0, row16, ADDR_MOD_6, p_movd2b::MOV_1_ROW, 0)>();
    platform::issue<TT_OP_TRNSPSRCB>();
    platform::issue<TT_OP_MOVB2D(0, row16, ADDR_MOD_2, p_movb2d::MOV_4_ROWS, 0)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 4, ADDR_MOD_2, p_movb2d::MOV_4_ROWS, 0)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 8, ADDR_MOD_2, p_movb2d::MOV_4_ROWS, 0)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 0)>();
    // Row 32 likewise, as Dest rows 32..47.
    platform::issue<TT_OP_MOVD2B(0, row16, ADDR_MOD_6, p_movd2b::MOV_1_ROW, 0)>();
    platform::issue<TT_OP_TRNSPSRCB>();
    platform::issue<TT_OP_MOVB2D(0, row16, ADDR_MOD_6, p_movb2d::MOV_4_ROWS, 0)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 4, ADDR_MOD_6, p_movb2d::MOV_4_ROWS, 4)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 8, ADDR_MOD_6, p_movb2d::MOV_4_ROWS, 8)>();
    platform::issue<TT_OP_MOVB2D(0, row16 + 12, ADDR_MOD_6, p_movb2d::MOV_4_ROWS, 12)>();
    // Release SrcB (the scaler) and reset every counter.
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD)>();
}

inline __attribute__((always_inline)) void record_sum()
{
    // Rows 0-7 and 8-15 of faces 0 and 2 by the scaler's face 0, then of faces 1 and 3 by its face 1.
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0)>();
    platform::issue<TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0)>();
}

} // namespace reduce_detail

template <reduce_params P>
inline void reduce_configure()
{
    using namespace reduce_detail;
    static_assert(P.math_fidelity == 0 || (P.math_fidelity >= 2 && P.math_fidelity <= 4), "reduce: fidelity LoFi, HiFi2, HiFi3 or HiFi4");
    static_assert(P.tiles >= 1 && P.tiles <= 1023, "reduce: 1 .. 1023 tiles per row (a MOP count)");

    math_configure_common<P.dest_fp32>();

    if constexpr (P.max)
    {
        // 1: SrcA to the next face (cr), SrcB to the scaler's row 0. 2: Dest += 4 (cr). 3: Dest += 20 (cr), row 12 ->
        // row 32. 6: nothing moves, the fidelity phase cleared (1.0 sets it per call).
        platform::set_math_addr_mod<ADDR_MOD_1, math_addr_mod {counter_step {16, 0, 1}, counter_step {0, 1, 0}, dest_step {0, 0, 0}}>();
        platform::set_math_addr_mod<ADDR_MOD_2, math_addr_mod {counter_step {}, counter_step {}, dest_step {4, 0, 1}}>();
        platform::set_math_addr_mod<ADDR_MOD_3, math_addr_mod {counter_step {}, counter_step {}, dest_step {20, 0, 1}}>();
        platform::set_math_addr_mod<ADDR_MOD_6, math_addr_mod {counter_step {}, counter_step {}, dest_step {}, 0, 1}>();
        hal::replay::record<max_replay>([] __attribute__((always_inline)) { record_max(); });
        // Per tile: faces 0, 1 into row 0; Dest to row 32 (4 x 8); faces 2, 3 into row 32; release SrcA (the tile).
        hal::mop::program(hal::mop::loop(
            P.tiles,
            pool_pair,
            hal::mop::loop(4, TT_OP_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D)),
            pool_pair,
            TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD)));
    }
    else
    {
        // 0: next 8 SrcB rows and Dest rows. 1: on to the second face row (SrcB, Dest += 24). 2: SrcA to the scaler's
        // face 1, SrcB to data face 1 (cr + 16), Dest back (cr). 3: everything back, the next fidelity phase.
        platform::set_math_addr_mod<ADDR_MOD_0, math_addr_mod {counter_step {}, counter_step {8, 0, 0}, dest_step {8, 0, 0}}>();
        platform::set_math_addr_mod<ADDR_MOD_1, math_addr_mod {counter_step {}, counter_step {24, 0, 0}, dest_step {24, 0, 0}}>();
        platform::set_math_addr_mod<ADDR_MOD_2, math_addr_mod {counter_step {16, 0, 0}, counter_step {16, 0, 1}, dest_step {0, 0, 1}}>();
        platform::set_math_addr_mod<
            ADDR_MOD_3,
            math_addr_mod {counter_step {0, 1, 1}, counter_step {0, 1, 1}, dest_step {0, 1, 1}, static_cast<std::uint8_t>(high_fidelity(P) ? 1 : 0), 0}>();
        hal::replay::record<sum_replay>([] __attribute__((always_inline)) { record_sum(); });
        // Per tile: every fidelity phase, then release SrcB (the tile) and reset the counters and the phase.
        hal::mop::program(hal::mop::loop(
            P.tiles,
            hal::mop::loop(phases(P), TT_OP_REPLAY(sum_replay.start, sum_replay.count, 0, 0)),
            TT_OP_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
    }

    // Both instructions release their banks (no dvalid-clear override); compute substitutes Src zeros.
    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)>();
    math_src_zero_flag(0);
}

// Every row (run): `tiles` tiles into Dest tile `row` + r * 64.
template <reduce_params P, class Runs, class Tiles>
inline __attribute__((always_inline)) void reduce_execute(const std::uint32_t row, const Runs runs, const Tiles tiles)
{
    using namespace reduce_detail;
    constexpr std::uint32_t tile_rows = 64; // a 32x32 tile in Dest rows, in either Dest mode
    if constexpr (!is_ct_v<Tiles>)
    {
        LLK2_ASSERT(value(tiles) >= 1 && value(tiles) <= P.tiles, "reduce: 1 .. the bound tiles per row");
        hal::mop::update(hal::mop::outer_count, value(tiles));
    }
    for (std::uint32_t r = 0; r < value(runs); r++)
    {
        math_dest_row(row + r * tile_rows);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        if constexpr (P.max)
        {
            if constexpr (P.dest_fp32)
            {
                // The moves read SrcA's format: Tf32, not the format the pooled tiles left implied.
                platform::setc16<DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32>(1);
                math_src_zero_flag(1);
                platform::rmw<LLK2_FIELD(ALU_FORMAT_SPEC_REG0_SrcA)>(static_cast<std::uint32_t>(DataFormat::Tf32));
            }
            transpose_rows();
            if constexpr (P.dest_fp32)
            {
                platform::setc16<DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32>(0);
                math_src_zero_flag(0);
            }
        }
        else
        {
            platform::issue<TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F)>();
        }
    }
}

// Configured state (llk_lib/configured.h): one tag per plan. A max with a 32-bit Dest sets SrcA's format in
// execute (and leaves it): it always configures. A run-time row length sets the MOP's count in every execute.
template <reduce_params P>
inline char reduce_configured_tag = 0;

// The entry: the Plan's walk into the Dest tensor at `row`.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void reduce(const Counts& counts, const std::uint32_t row)
{
    static_assert(On == Thread::Math, "reduce: the FPU is driven from the math thread");
    constexpr reduce_params P = reduce_params_from(Pl);
    if constexpr (runs_on<On>)
    {
        static_assert(Pl.walk.held == (P.max ? Where::SrcB : Where::SrcA), "reduce: the scaler is held (SrcB for a max, SrcA for a sum)");
        static_assert(Pl.in0.num_faces == 4 && Pl.in0.face_r_dim == 16, "reduce: 32x32 tiles");
        if constexpr (P.max && P.dest_fp32)
        {
            reduce_configure<P>();
        }
        else
        {
            configured::configure_or_keep(
                &reduce_configured_tag<P>,
                [&]() __attribute__((always_inline)) { reduce_configure<P>(); },
                [&]() __attribute__((always_inline)) { math_configured_counters_reset(); });
        }
        reduce_execute<P>(row, walk_count<Pl.walk.runs_of, Pl.walk.runs>(counts), walk_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts));
    }
}

} // namespace llk::llk_lib
