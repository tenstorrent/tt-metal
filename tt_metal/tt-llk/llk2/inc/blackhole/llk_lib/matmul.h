// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// matmul (math half): Dest += SrcB x SrcA, one 32x32 output tile per held/streamed tile pair, over the Plan's walk.
//
//   matmul_params              which operand is held, the walk's bounds, transpose, fidelity, Dest mode
//   matmul_params_from(Plan)
//   matmul_configure<P>()      Dest mode, address modifiers, a replay of one tile's 16 MVMULs, the MOP that plays it
//                              once per fidelity phase, Src zero flag, counters reset
//   matmul_execute<P>(...)     per output tile: the Dest row, the MOP; the held Src bank released after each run
//   matmul<On, Pl>(...)        the entry: on the math thread, configure then execute
//
// One tile (Dest 32x32 += SrcB 32x32 x SrcA 32x32) is 16 MVMULs of 8 SrcB rows by a 16x16 SrcA face. The face
// order and the address modifiers are 1.0's (llk_math_matmul.h, 32x32 tiles), so each output datum adds its
// products in 1.0's order and 2.0 is bit-exact with it:
//   B0A0 B0A0 B0A1 B0A1 | B2A0 B2A0 B2A1 B2A1 | B1A2 B1A2 B1A3 B1A3 | B3A2 B3A2 B3A3 B3A3
// (B: SrcB rows in 8-row halves of in0's faces, A: in1's faces). transpose swaps A1 and A2 (SrcA steps 32, not
// 16). The last MVMUL resets the counters and steps the fidelity phase (HiFi), or releases the streamed bank
// (LoFi); with HiFi the MOP's end op releases it after the last phase.
// Not ported: tiles other than 32x32; the throttled MOPs 1.0 switches to on a firmware flag (spec-feedback.md).

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/work_counts.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct matmul_params
{
    bool hold_in0               = true; // in0 (SrcB) held, in1 (SrcA) streamed; else the other way round
    bool transpose              = false;
    std::uint32_t math_fidelity = 0; // phases: 0 (LoFi) is one, HiFi2/3/4 are 2/3/4
    bool dest_fp32              = false;
    bool int_math               = false;
    std::uint32_t tile_cols     = 1; // Dest tiles per output tile row
};

constexpr matmul_params matmul_params_from(const Plan& p)
{
    return matmul_params {
        p.walk.held == Where::SrcB, p.math.transpose_faces, p.math.math_fidelity, p.math.dest_fp32, is_integer_format(p.in1.reads), p.work.tile_cols};
}

namespace matmul_detail
{

using platform::counter_step;
using platform::dest_step;
using platform::math_addr_mod;

constexpr std::uint32_t phases(const matmul_params& p)
{
    return p.math_fidelity == 0 ? 1 : p.math_fidelity;
}

constexpr bool high_fidelity(const matmul_params& p)
{
    return p.math_fidelity != 0;
}

// The Src bank each tile releases (the streamed one) and each run releases (the held one), as SETRWC/MVMUL clears.
constexpr std::uint32_t streamed_clear(const matmul_params& p)
{
    return p.hold_in0 ? ckernel::p_setrwc::CLR_A : ckernel::p_setrwc::CLR_B;
}

constexpr std::uint32_t held_clear(const matmul_params& p)
{
    return p.hold_in0 ? ckernel::p_setrwc::CLR_B : ckernel::p_setrwc::CLR_A;
}

inline constexpr hal::replay::BufferRange tile_replay {16, 16}; // the math thread's half (1.0's replay_buf_offset)

constexpr std::uint32_t mvmul(const std::uint32_t clear, const std::uint32_t addr_mod)
{
    return TT_OP_MVMUL(clear, 0, addr_mod, 0);
}

template <matmul_params P>
inline __attribute__((always_inline)) void record_tile()
{
    using ckernel::ADDR_MOD_0;
    using ckernel::ADDR_MOD_1;
    using ckernel::ADDR_MOD_2;
    using ckernel::ADDR_MOD_4;
    using ckernel::ADDR_MOD_5;
    constexpr std::uint32_t none = ckernel::p_setrwc::CLR_NONE;
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B0A0
    platform::issue<mvmul(none, ADDR_MOD_1)>(); // B0A0
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B0A1 (A2 transposed)
    platform::issue<mvmul(none, ADDR_MOD_2)>(); // B0A1
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B2A0
    platform::issue<mvmul(none, ADDR_MOD_1)>(); // B2A0
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B2A1
    platform::issue<mvmul(none, ADDR_MOD_4)>(); // B2A1
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B1A2 (A1 transposed)
    platform::issue<mvmul(none, ADDR_MOD_1)>(); // B1A2
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B1A3
    platform::issue<mvmul(none, ADDR_MOD_2)>(); // B1A3
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B3A2
    platform::issue<mvmul(none, ADDR_MOD_1)>(); // B3A2
    platform::issue<mvmul(none, ADDR_MOD_0)>(); // B3A3
    // B3A3: counters back to the tile's start, next fidelity phase (HiFi) or release the streamed bank (LoFi).
    platform::issue<mvmul(high_fidelity(P) ? none : streamed_clear(P), ADDR_MOD_5)>();
}

} // namespace matmul_detail

template <matmul_params P, bool Common = true>
inline void matmul_configure()
{
    using namespace matmul_detail;
    static_assert(P.math_fidelity == 0 || (P.math_fidelity >= 2 && P.math_fidelity <= 4), "matmul: fidelity LoFi, HiFi2, HiFi3 or HiFi4");

    math_configure_common_or_stall<Common, P.dest_fp32, P.int_math>();

    // 0: next 8 SrcB rows and 8 Dest rows. 1: next SrcA face (two faces on, transposed), SrcB back to the face's
    // start. 2: SrcA back, SrcB on to in0's second face row. 4: SrcA to the second face column (first face row,
    // transposed), SrcB wraps to in0's second face, Dest back to the tile's second half. 5: all back to the tile's
    // start and the next fidelity phase.
    platform::set_math_addr_mod<ckernel::ADDR_MOD_0, math_addr_mod {counter_step {0, 0, 0}, counter_step {8, 0, 0}, dest_step {8, 0, 0}}>();
    platform::set_math_addr_mod<ckernel::ADDR_MOD_1, math_addr_mod {counter_step {P.transpose ? 32 : 16, 0, 0}, counter_step {0, 0, 1}, dest_step {8, 0, 0}}>();
    platform::set_math_addr_mod<ckernel::ADDR_MOD_2, math_addr_mod {counter_step {0, 0, 1}, counter_step {32, 0, 1}, dest_step {8, 0, 0}}>();
    platform::
        set_math_addr_mod<ckernel::ADDR_MOD_4, math_addr_mod {counter_step {P.transpose ? 16 : 32, 0, 1}, counter_step {48, 0, 1}, dest_step {0, 0, 1}}>();
    platform::set_math_addr_mod<
        ckernel::ADDR_MOD_5,
        math_addr_mod {counter_step {0, 1, 1}, counter_step {0, 1, 1}, dest_step {0, 1, 1}, static_cast<std::uint8_t>(high_fidelity(P) ? 1 : 0), 0}>();

    hal::replay::record<tile_replay>([] __attribute__((always_inline)) { record_tile<P>(); });
#if !defined(LLK2_MATMUL_NO_MOP)
    constexpr std::uint32_t play = TT_OP_REPLAY(tile_replay.start, tile_replay.count, 0, 0);
    if constexpr (high_fidelity(P))
    {
        // Every phase, then release the streamed bank and reset the counters and the phase.
        hal::mop::program(hal::mop::loop(1, hal::mop::loop(phases(P), play), TT_OP_SETRWC(streamed_clear(P), 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)));
    }
    else
    {
        hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, play)));
    }
#endif

    // MVMUL releases its banks (no dvalid-clear override); compute substitutes Src zeros (UInt16 keeps them).
    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
    math_src_zero_flag(0);
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
}

// The walk: per step, per run, every streamed tile; output tile (r, c) at Dest row `row` + (r * cols + c) * 64.
template <matmul_params P, class Steps, class Runs, class Tiles>
inline __attribute__((always_inline)) void matmul_execute(const std::uint32_t row, const Steps steps, const Runs runs, const Tiles tiles)
{
    using namespace matmul_detail;
    constexpr std::uint32_t tile_rows = 64; // a 32x32 tile in Dest rows, in either Dest mode
    for (std::uint32_t s = 0; s < value(steps); s++)
    {
        for (std::uint32_t r = 0; r < value(runs); r++)
        {
            for (std::uint32_t t = 0; t < value(tiles); t++)
            {
                const std::uint32_t tile = P.hold_in0 ? r * P.tile_cols + t : t * P.tile_cols + r;
                math_dest_row(row + tile * tile_rows);
#if defined(LLK2_MATMUL_NO_MOP)
                // The MOP's sequence issued here (no MOP program, so no wait for the MOP expander in configure):
                // the tile's replay once per fidelity phase, then (HiFi) release the streamed bank and reset.
#pragma GCC unroll 4
                for (std::uint32_t ph = 0; ph < phases(P); ph++)
                {
                    hal::replay::run<tile_replay>();
                }
                if constexpr (high_fidelity(P))
                {
                    platform::issue<TT_OP_SETRWC(streamed_clear(P), 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
                }
#else
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
#endif
            }
            platform::issue<TT_OP_SETRWC(held_clear(P), 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
        }
    }
}

// Configured state (llk_lib/configured.h): one tag per plan; execute leaves the configuration (address modifiers,
// the tile replay, the MOP) as configure set it.
template <matmul_params P>
inline char matmul_configured_tag = 0;

// The tag's key: the plan without the output tile row length (execute's Dest walk only).
constexpr matmul_params matmul_configured_key(matmul_params p)
{
    p.tile_cols = 1;
    return p;
}

// The configure step of the entry. Kept: the thread holds P's configuration (configured.h, compile-time form):
// only the counter resets.
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void matmul_prepare()
{
    if constexpr (runs_on<On>)
    {
        constexpr matmul_params P = matmul_params_from(Pl);
        if constexpr (Kept)
        {
            configured::check_kept(&matmul_configured_tag<matmul_configured_key(P)>);
            math_configured_counters_reset();
        }
        else
        {
            configured::configure_or_keep_part<false>(
                &matmul_configured_tag<matmul_configured_key(P)>,
                &math_common_configured_tag<P.dest_fp32, P.int_math>,
                [&]() __attribute__((always_inline)) { matmul_configure<P>(); },
                [&]() __attribute__((always_inline)) { matmul_configure<P, false>(); },
                [&]() __attribute__((always_inline)) { math_configured_counters_reset(); });
        }
    }
}

// The entry: the Plan's walk into the Dest tensor at `row`.
template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void matmul(const Counts& counts, const std::uint32_t row)
{
    static_assert(On == Thread::Math, "matmul: the FPU is driven from the math thread");
    constexpr matmul_params P = matmul_params_from(Pl);
    if constexpr (runs_on<On>)
    {
        static_assert(Pl.walk.held == Where::SrcA || Pl.walk.held == Where::SrcB, "matmul: a held walk");
        matmul_prepare<On, Pl, Kept>();
        matmul_execute<P>(
            row,
            walk_count<Pl.walk.steps_of, Pl.walk.steps>(counts),
            walk_count<Pl.walk.runs_of, Pl.walk.runs>(counts),
            walk_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts));
    }
}

} // namespace llk::llk_lib
