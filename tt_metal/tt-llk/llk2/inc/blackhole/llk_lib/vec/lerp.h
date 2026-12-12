// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_lerp: a + w * (b - a) (1.0's lerp_tile without fast_interpolate); three Dest operands a (start), b (end), w
// (weight), the result in a. A vec_ternary function (llk_lib/vec_ternary.h walks the tiles): face() is one whole
// tile, 1.0's VectorMode::None with 32 iterations on Blackhole, a, b and w at sfpi rows ia, ib, iw from the tile base.
//
// Arithmetic as 1.0's _calculate_lerp_half_scale_, so it is bit-exact: at half scale, h = a * 0.5, d = b * 0.5 - h
// (one SFPMAD), r = w * d + h (one SFPMAD), result r * 2. No intermediate overflows for w in [0, 1]; a value below
// 2^-125 flushes at the halved scale. With a 16-bit Dest the result is rounded to bf16 nearest-even for the store
// (bits + 0x7fff + bit 16; the store keeps the high half).
//
// Schedule as 1.0's: one row per iteration, rotated, so no instruction reads an SFPMAD result right after it is
// issued: row r's loads and half-scale MADs overlap row r - 1's scale-back and store. The store steps Dest by one
// vector (2 rows) through ADDR_MOD_5, which init programs on the driving thread; the loads that follow a store read
// relative to the new row.

#include <cstdint>

#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace vec_lerp_detail
{

inline constexpr std::uint32_t store_step_mod = 5; // ADDR_MOD_5: Dest += 2 rows (one vector)

#if LLK2_SFPU_THREAD
// FP32 bits rounded to bf16 nearest-even for a 16-bit store: the round bit (bit 16) and the bias are added, the low
// half left as is (the store drops it). Split so the last row can issue the two adds apart.
sfpi_inline sfpi::vUInt round_bit(const sfpi::vFloat x)
{
    return (sfpi::as<sfpi::vUInt>(x) << 15) >> 31;
}

sfpi_inline sfpi::vFloat rounded(const sfpi::vFloat x, const sfpi::vUInt bit, const sfpi::vUInt bias)
{
    return sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x) + bias + bit);
}
#endif

} // namespace vec_lerp_detail

template <>
struct vec_function<VecFunction::Lerp>
{
    template <vec_params P>
    static constexpr bool whole_tile()
    {
        return true;
    }

    template <vec_params P>
    static void init()
    {
        platform::set_math_addr_mod(vec_lerp_detail::store_step_mod, 0, 0, 2);
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop, const std::uint32_t ia, const std::uint32_t ib, const std::uint32_t iw)
    {
        using namespace vec_lerp_detail;
        static_assert(Loop::iterations >= 2 && Loop::step == 1, "vec_lerp: a first and a last row, one vector apart");
        constexpr bool round    = !P.dest_fp32;
        const sfpi::vFloat half = 0.5f;
        sfpi::vUInt bias; // set and read only when rounding
        if constexpr (round)
        {
            bias = 0x7fffU;
        }

        // Row 0: its half-scale result, kept for the next iteration.
        sfpi::vFloat r;
        {
            const sfpi::vFloat a = sfpi::dst_reg[ia];
            const sfpi::vFloat h = a * 0.5f;
            const sfpi::vFloat b = sfpi::dst_reg[ib];
            const sfpi::vFloat w = sfpi::dst_reg[iw];
            const sfpi::vFloat d = b * half - h;
            r                    = w * d + h;
        }
        // Rows 1 .. n - 2: Dest stands at the row before (row - 1); the store of that row moves it to this one.
#pragma GCC unroll 16
        for (std::uint32_t row = 1; row < Loop::iterations - 1; row++)
        {
            const sfpi::vFloat a = sfpi::dst_reg[ia + 1];
            sfpi::vFloat out     = r * 2.0f;
            const sfpi::vFloat h = a * 0.5f;
            if constexpr (round)
            {
                out = rounded(out, round_bit(out), bias);
            }
            const sfpi::vFloat b                   = sfpi::dst_reg[ib + 1];
            const sfpi::vFloat d                   = b * half - h;
            sfpi::dst_reg[ia].mode(store_step_mod) = out;
            const sfpi::vFloat w                   = sfpi::dst_reg[iw];
            r                                      = w * d + h;
        }
        // The last row: the previous row's store goes between this row's scale-back and its store; with rounding, the
        // previous row's second add right after the last SFPMAD.
        {
            const sfpi::vFloat a = sfpi::dst_reg[ia + 1];
            sfpi::vFloat out     = r * 2.0f;
            const sfpi::vFloat h = a * 0.5f;
            sfpi::vUInt out_bit;
            if constexpr (round)
            {
                out_bit = round_bit(out);
                out     = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(out) + bias);
            }
            const sfpi::vFloat b      = sfpi::dst_reg[ib + 1];
            const sfpi::vFloat d      = b * half - h;
            const sfpi::vFloat w      = sfpi::dst_reg[iw + 1];
            const sfpi::vFloat last_r = w * d + h;
            if constexpr (round)
            {
                out = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(out) + out_bit);
            }
            sfpi::vFloat last                      = last_r * 2.0f;
            sfpi::dst_reg[ia].mode(store_step_mod) = out;
            if constexpr (round)
            {
                last = rounded(last, round_bit(last), bias);
            }
            sfpi::dst_reg[ia].mode(store_step_mod) = last;
        }
    }
#endif
};

} // namespace llk::llk_lib
