// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_welford (math): Welford's running statistics on the SFPU, the state kept in a Dest tensor. The SFPI bodies
// are llk_lib/vec/welford.h; the SFPU setup is the vec driver's (vec_configure), whose init records the rows'
// replay; the walk is here.
//
//   vec_welford_params                      the step, accumulate, table or division, Dest mode
//   vec_welford_params_from(Plan)
//   vec_welford_configure<P>()              vec_configure: SFPU drained, FP32 mode, ADDR_MOD_7, lanes, counters,
//                                           then the step's init (LReg 11 = -1, the replay of the four rows)
//   vec_welford_execute<P>(x, n, s, t, i)   the state from stats row s (or zero), every row of n tiles at Dest rows
//                                           x, x + 64, ... as samples i, i + 1, ..., the state back to row s
//   vec_welford_finalize_execute<P>(s, t, c)  mean and M2 / c into row 0 of stats' two tiles
//   share_l1_address<On>(a)                 an L1 address read on unpack, the same value on every thread
//
// Departures from the shape (both recorded in the run's spec-feedback):
// - Math reads L1: the reciprocal table at t (an L1 byte address the kernel got through share_l1_address). The
//   spec's math side takes no L1 address; 1.0's welford_update reads the same table on math.
// - The state lives in Dest between calls (no state between ops): each call loads and stores two LRegs more than
//   1.0's welford_update, and records the replay again in configure.
//
// The Dest offset (MATH_Offset) moves between the stats and the x tiles inside one call: a SETC16 of it needs no
// wait (SFPU instructions read it as they leave the thread).

#include <cstdint>

#include "hal/sync.h"
#include "llk_lib/math_common.h"
#include "llk_lib/thread.h"
#include "llk_lib/vec.h"
#include "llk_lib/vec/welford.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct vec_welford_params
{
    VecFunction function    = VecFunction::Welford;
    bool accumulate         = true;
    bool table              = false;
    bool dest_fp32          = true;
    std::uint32_t num_faces = 4;
};

constexpr vec_welford_params vec_welford_params_from(const Plan& p)
{
    return vec_welford_params {p.math.vec, p.math.accumulate, p.math.vec_table, p.math.dest_fp32, p.work.num_faces};
}

inline constexpr std::uint32_t welford_tile_rows = 64; // a 32x32 tile in Dest rows
inline constexpr std::uint32_t welford_samples   = 32; // samples per tile: its rows

template <vec_welford_params P>
inline __attribute__((always_inline)) void vec_welford_configure()
{
    static_assert(P.dest_fp32, "vec_welford: a 32-bit Dest");
    vec_configure<vec_params {P.function, VecForm::Exact, VecRegion::All, P.dest_fp32, P.num_faces}>();
}

#if LLK2_SFPU_THREAD
template <vec_welford_params P, class Count>
inline __attribute__((always_inline)) void vec_welford_execute(
    const std::uint32_t x_row, const Count n, const std::uint32_t stats_row, const std::uint32_t table, const std::uint32_t start)
{
    using F = vec_function<VecFunction::Welford>;
    math_dest_row(stats_row);
    F::template load_state<P.accumulate>();
    for (std::uint32_t t = 0; t < value(n); t++)
    {
        math_dest_row(x_row + t * welford_tile_rows);
        F::template tile<P.table>(table, start + t * welford_samples);
    }
    math_dest_row(stats_row);
    F::store_state();
}

template <vec_welford_params P>
inline __attribute__((always_inline)) void vec_welford_finalize_execute(const std::uint32_t stats_row, const std::uint32_t table, const std::uint32_t count)
{
    math_dest_row(stats_row);
    vec_function<VecFunction::WelfordFinalize>::template finalize<P.table>(table, count);
}
#endif

// The entries (math only). x_row, stats_row: the tensors' first Dest rows; table: the reciprocal table's L1 byte
// address on math (unused when P.table is false); start: the samples already folded into stats.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void vec_welford(
    const Counts& counts, const std::uint32_t x_row, const std::uint32_t stats_row, const std::uint32_t table, const std::uint32_t start)
{
    static_assert(On == Thread::Math, "vec_welford runs on the math thread's SFPU");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_welford_params P = vec_welford_params_from(Pl);
        static_assert(P.function == VecFunction::Welford, "vec_welford: the Welford step");
        vec_welford_configure<P>();
        vec_welford_execute<P>(x_row, value(counts.rows) * value(counts.cols), stats_row, table, start);
#endif
    }
}

template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void vec_welford_finalize(const std::uint32_t stats_row, const std::uint32_t table, const std::uint32_t count)
{
    static_assert(On == Thread::Math, "vec_welford_finalize runs on the math thread's SFPU");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_welford_params P = vec_welford_params_from(Pl);
        static_assert(P.function == VecFunction::WelfordFinalize, "vec_welford_finalize: the finalize step");
        vec_welford_configure<P>();
        vec_welford_finalize_execute<P>(stats_row, table, count);
#endif
    }
}

// An L1 address valid on every thread: unpack (where a buffer's pointer is right) sends it to math and pack
// through the mailboxes, as 1.0's get_tile_address does. Every thread calls it; each gets unpack's value.
inline __attribute__((always_inline)) std::uint32_t share_l1_address(const std::uint32_t address)
{
    if constexpr (runs_on<Thread::Unpack>)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(address);
        hal::sync::mailbox::write<hal::sync::Riscv::Pack>(address);
        return address;
    }
    else if constexpr (runs_on<Thread::Math> || runs_on<Thread::Pack>)
    {
        return hal::sync::mailbox::read<hal::sync::Riscv::Unpack>();
    }
    else
    {
        return address;
    }
}

} // namespace llk::llk_lib
