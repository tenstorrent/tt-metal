// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_welford and vec_welford_finalize: Welford's online mean and M2 over the rows of Dest tiles, one running
// statistic per tile column (a lane), and the step that turns M2 into a variance. 1.0's ckernel_sfpu_welfords
// (_calculate_welfords_tile_, _store_mean_m2_to_dst_, _load_mean_m2_from_dst_, _clear_previous_mean_and_m2_,
// _store_mean_var_to_dst_row_) instruction for instruction, so the result is bit-exact with it.
//
// Registers (1.0's protocol): LReg4 mean, LReg5 M2, LReg6 the new mean, LReg7 1/(n + 1), LRegs 0..3 four tile rows
// (one sample each per lane), LReg 11 -1. Per sample x with reciprocal r:
//   d = x - mean;  mean' = d * r + mean;  M2' = (x - mean) * (x - mean') + M2;  mean = mean'
// as six instructions per input register, recorded once in the replay buffer (slots 0..23) and played per row.
// A tile is eight blocks of four rows: SFPTRANSP, four loads (faces 0/1 or 2/3, even and odd columns), SFPTRANSP,
// which leaves one tile row per LReg 0..3 with the tile's 32 columns across the lanes.
//
// The state in Dest (the stats tensor, two tiles): the mean at its row 0 and M2 at row 64, each as one SFPSTORE
// of LReg4 / LReg5 (rows 0..3 of face 0, even columns): 1.0's welford_save_state layout. Finalize leaves the mean
// in row 0 of the first tile and the variance (M2 / n) in row 0 of the second, in column order; rows 1..3 of
// faces 0 and 1 are zeros.
//
// The reciprocal of sample count n + 1 comes from a table in L1 (word n) or from a division on the math RISC-V,
// as 1.0's welford calls with and without a reciprocal_lut.
//
// Not functions of the vec driver's face walk: the driver's configure (llk_lib/vec.h) runs with these entries'
// init; llk_lib/vec_welford.h walks the tiles.

#include <cstdint>

#include "hal/replay.h"
#include "llk_lib/platform/sfpu_lreg.h"
#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace welford_detail
{

using namespace platform::lreg;

inline constexpr std::uint32_t row_instructions = 6;
inline constexpr hal::replay::BufferRange rows_replay {0, 4 * row_instructions}; // 1.0's slots
inline constexpr std::uint32_t m2_offset = 64;                                   // the M2 tile, in Dest rows

// One sample per lane from input register X (1.0's _compute_welfords_row_).
template <std::uint32_t X>
inline __attribute__((always_inline)) void record_row()
{
    platform::sfpu_mad<neg1, r4, X, r6>(); // d = x - mean
    platform::sfpu_mad<r6, r7, r4, r6>();  // mean' = d * r + mean
    platform::sfpu_mad<neg1, r4, X, r4>(); // x - mean
    platform::sfpu_mad<neg1, r6, X, X>();  // x - mean'
    platform::sfpu_mad<r4, X, r5, r5>();   // M2 += (x - mean) * (x - mean')
    platform::sfpu_mov<r6, r4>();          // mean = mean'
}

inline __attribute__((always_inline)) void record_rows()
{
    hal::replay::record<rows_replay>(
        [] __attribute__((always_inline))
        {
            record_row<r0>();
            record_row<r1>();
            record_row<r2>();
            record_row<r3>();
        });
}

template <std::uint32_t X>
inline __attribute__((always_inline)) void play_row()
{
    hal::replay::run<hal::replay::BufferRange {X * row_instructions, row_instructions}>();
}

// LReg7 = 1 / (n + 1): word n of the table at `table` (an L1 byte address), or by division.
template <bool Table>
inline __attribute__((always_inline)) void load_reciprocal(const std::uint32_t table, const std::uint32_t n)
{
    if constexpr (Table)
    {
        platform::sfpu_load_bits<r7>(reinterpret_cast<const std::uint32_t*>(table)[n]);
    }
    else
    {
        platform::sfpu_load_bits<r7>(__builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(n + 1)));
    }
}

// Block (I, J) of the tile at the Dest offset: tile rows 16 I + 4 J .. + 3, samples n .. n + 3.
template <bool Table, std::uint32_t I, std::uint32_t J>
inline __attribute__((always_inline)) void block(const std::uint32_t table, const std::uint32_t n)
{
    constexpr std::uint32_t at = I * 32 + J * 4;
    platform::sfpu_transpose();
    platform::sfpu_load<r0, at>();
    platform::sfpu_load<r1, at + 2>();
    platform::sfpu_load<r2, at + 16>();
    platform::sfpu_load<r3, at + 18>();
    platform::sfpu_transpose();

    load_reciprocal<Table>(table, n);
    play_row<r0>();
    load_reciprocal<Table>(table, n + 1);
    play_row<r1>();
    load_reciprocal<Table>(table, n + 2);
    play_row<r2>();
    load_reciprocal<Table>(table, n + 3);
    play_row<r3>();
}

} // namespace welford_detail

template <>
struct vec_function<VecFunction::Welford>
{
    // The replayed rows. Their subtractions read LReg 11 as -1: on Blackhole that register is the SFPI compiler's
    // fixed -1 (no vConstFloatPrgm names it), which no 1.0 or 2.0 code reprograms.
    template <vec_params P>
    static void init()
    {
#if LLK2_SFPU_THREAD
        welford_detail::record_rows();
#endif
    }

#if LLK2_SFPU_THREAD
    // The state from the stats tensor at the Dest offset (1.0's welford_restore_state), or zero (welford_init).
    template <bool Accumulate>
    __attribute__((always_inline)) static void load_state()
    {
        using namespace platform::lreg;
        if constexpr (Accumulate)
        {
            platform::sfpu_load<r4, 0>();
            platform::sfpu_load<r5, welford_detail::m2_offset>();
        }
        else
        {
            platform::sfpu_load_imm<r4, 0, 0>();
            platform::sfpu_load_imm<r5, 0, 0>();
        }
    }

    // The state into the stats tensor at the Dest offset (1.0's welford_save_state).
    __attribute__((always_inline)) static void store_state()
    {
        using namespace platform::lreg;
        platform::sfpu_store<r4, 0>();
        platform::sfpu_store<r5, welford_detail::m2_offset>();
    }

    // Every row of the tile at the Dest offset, samples n .. n + 31.
    template <bool Table>
    __attribute__((always_inline)) static void tile(const std::uint32_t table, const std::uint32_t n)
    {
        welford_detail::block<Table, 0, 0>(table, n);
        welford_detail::block<Table, 0, 1>(table, n + 4);
        welford_detail::block<Table, 0, 2>(table, n + 8);
        welford_detail::block<Table, 0, 3>(table, n + 12);
        welford_detail::block<Table, 1, 0>(table, n + 16);
        welford_detail::block<Table, 1, 1>(table, n + 20);
        welford_detail::block<Table, 1, 2>(table, n + 24);
        welford_detail::block<Table, 1, 3>(table, n + 28);
    }
#endif
};

template <>
struct vec_function<VecFunction::WelfordFinalize>
{
    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    // The state at the Dest offset -> mean in row 0 of the first tile, M2 / count in row 0 of the second
    // (1.0's welford_restore_state, then _store_mean_var_to_dst_row_ with the reciprocal of count).
    template <bool Table>
    __attribute__((always_inline)) static void finalize(const std::uint32_t table, const std::uint32_t count)
    {
        using namespace platform::lreg;
        constexpr std::uint32_t m2 = welford_detail::m2_offset;
        vec_function<VecFunction::Welford>::load_state<true>();
        welford_detail::load_reciprocal<Table>(table, count - 1);
        platform::sfpu_mov<r4, r0>();
        platform::sfpu_load_imm<r1, 0, 0>();
        platform::sfpu_load_imm<r2, 0, 0>();
        platform::sfpu_load_imm<r3, 0, 0>();
        platform::sfpu_mad<r7, r5, zero, r4>(); // variance = M2 / count
        platform::sfpu_load_imm<r5, 0, 0>();
        platform::sfpu_load_imm<r6, 0, 0>();
        platform::sfpu_load_imm<r7, 0, 0>();
        platform::sfpu_transpose(); // each value to row 0 of its face column
        platform::sfpu_store<r0, 0>();
        platform::sfpu_store<r1, 2>();
        platform::sfpu_store<r2, 16>();
        platform::sfpu_store<r3, 18>();
        platform::sfpu_store<r4, m2>();
        platform::sfpu_store<r5, m2 + 2>();
        platform::sfpu_store<r6, m2 + 16>();
        platform::sfpu_store<r7, m2 + 18>();
    }
#endif
};

} // namespace llk::llk_lib
