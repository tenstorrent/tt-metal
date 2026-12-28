// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_welfords.h"
#include "sfpi.h"

// Statistics of one row computed in parts: several compute units each run Welford over an equal share of the
// row's samples, and their means and variances are combined into the row's. Each unit ships its mean and its
// variance as two 4-row Dest slots of one tile; the combine reads one such tile per unit.
//
// Dest addresses below are in Dest rows; the sfpi dst_reg index counts two Dest rows.

namespace ckernel {
namespace sfpu {

constexpr std::uint32_t WELFORDS_EXCHANGE_MEAN_SLOT = 0;                  // Dest row of a tile's mean slot
constexpr std::uint32_t WELFORDS_EXCHANGE_VAR_SLOT = WELFORDS_QUAD_ROWS;  // Dest row of its variance slot
constexpr std::uint32_t WELFORDS_EXCHANGE_MAX_UNITS = 4;                  // one Dest tile per unit

/**
 * @brief Store the variance next to the mean, in the variance slot of the same Dest tile.
 * @note Call right after the raw Face finalize (@ref welfords_store_mean_var_to_dst with
 *       WelfordsOutputLayout::Face, not grouped) on that tile: it leaves the mean in the tile's mean slot and
 *       the variance, M2 scaled by 1/N, in WELFORDS_M2_REG, which this stores.
 */
inline void welfords_exchange_store_var_slot() {
    TTI_SFPSTORE(WELFORDS_M2_REG, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_EXCHANGE_VAR_SLOT);
}

/**
 * @brief Combine the units' statistics: Dest tile t holds unit t's mean and variance slots.
 * @tparam C: Number of units, 2..4. Every unit covered the same number of samples.
 * @tparam ACCURATE_RSQRT: true runs the refined reciprocal square root, false the approximate one; the same
 *         choice @ref calculate_rsqrt makes from the Dest width and the approximation mode.
 * @param eps_bits: fp32 bits of the epsilon added to the variance.
 * @note Leaves rstd = rsqrt(var + eps) in the mean slot of tile 0 and shift = mean * rstd in the mean slot of
 *       tile 1. Tiles 2 and 3 are scratch, whatever C is.
 * @note Call @ref rsqrt_init with the matching approximation mode first.
 * @note On Quasar the scoreboard does not cover a Dest reload in the instruction right after a store to the
 *       same slot: the two parked values are stored so that the one reloaded first was stored first.
 */
template <std::uint32_t C, bool ACCURATE_RSQRT>
inline void welfords_exchange_combine(const std::uint32_t eps_bits) {
    static_assert(C >= 2 && C <= WELFORDS_EXCHANGE_MAX_UNITS, "one Dest tile per unit, and two scratch tiles");
    constexpr std::uint32_t T = WELFORDS_TILE_STRIDE / 2;        // dst_reg index of the next tile
    constexpr std::uint32_t V = WELFORDS_EXCHANGE_VAR_SLOT / 2;  // dst_reg index of the variance slot
    {
        sfpi::vFloat mean = sfpi::dst_reg[0];
        sfpi::vFloat var = sfpi::dst_reg[V];
        sfpi::vFloat sum = 0.0f;  // sum of d_t
#pragma GCC unroll 4
        for (std::uint32_t t = 1; t < C; ++t) {
            sfpi::vFloat d = sfpi::dst_reg[t * T];
            sfpi::vFloat var_t = sfpi::dst_reg[t * T + V];
            d = d - mean;  // mean is still unit 0's
            var = var + var_t;
            sum = sum + d;
            var = var + d * d;
        }
        const sfpi::vFloat inv_c = 1.0f / static_cast<float>(C);
        sum = sum * inv_c;
        var = var * inv_c;
        mean = mean + sum;
        var = var - sum * sum;
        const sfpi::vFloat eps = __builtin_bit_cast(float, eps_bits);
        var = var + eps;
        // Parked in the scratch tiles: the rsqrt needs the registers. The variance goes first: it is reloaded
        // straight away, and the mean's store is the instruction between its store and that reload.
        sfpi::dst_reg[3 * T] = var;
        sfpi::dst_reg[2 * T] = mean;
    }
    {
        sfpi::vFloat x = sfpi::dst_reg[3 * T];
        sfpi::vFloat rstd;
        if constexpr (ACCURATE_RSQRT) {
            rstd = _sfpu_rsqrt_body_(x);
        } else {
            rstd = sfpi::approx_recip(sfpi::approx_sqrt(x));
        }
        sfpi::vFloat mean = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[0] = rstd;
        sfpi::dst_reg[T] = mean * rstd;
    }
}

/**
 * @brief The lanes of LREG4 to row 0 of the current Dest tile, rows 1-3 zero: the Row layout of the Welford
 *        finalize.
 * @tparam RELOAD_SLOT: true loads LREG4 from the tile's mean slot first, false takes LREG4 as it is.
 * @note Clobbers LREG5-7, and its SFPTRANSP also transposes LREG0-3.
 * @note On Quasar the scoreboard does not cover a Dest reload in the instruction right after a store to the
 *       same slot. With RELOAD_SLOT the three immediates come before the reload, so this may directly follow
 *       the store to the mean slot.
 */
template <bool RELOAD_SLOT>
inline void _welfords_exchange_lanes_to_row0_() {
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, WELFORDS_FP16B_ZERO /* imm16: 0.0f */);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, WELFORDS_FP16B_ZERO /* imm16: 0.0f */);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, WELFORDS_FP16B_ZERO /* imm16: 0.0f */);
    if constexpr (RELOAD_SLOT) {
        TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_EXCHANGE_MEAN_SLOT);
    }
    TTI_SFPTRANSP;  // lane values -> rows: LREG4-7 hold the value in row 0
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_LEFT_EVEN);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_LEFT_ODD);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_RIGHT_EVEN);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_RIGHT_ODD);
}

/**
 * @brief Slot layout to tile rows: rstd to row 0 of tile 0 (the Row layout of the Welford finalize), shift to
 *        every row of tile 1.
 * @note Expects what @ref welfords_exchange_combine leaves. It may follow it in the same instruction stream:
 *       rstd is loaded before the shift, so each reload has one instruction after the store to its slot.
 */
inline void welfords_exchange_slots_to_rows() {
    TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, WELFORDS_EXCHANGE_MEAN_SLOT);  // rstd
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /* done */,
        WELFORDS_TILE_STRIDE + WELFORDS_EXCHANGE_MEAN_SLOT);  // shift
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, 0 /* instr_mod1: plain copy */);
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG2, 0 /* instr_mod1: plain copy */);
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, 0 /* instr_mod1: plain copy */);
    // Lane values -> rows: LREG0-3 then hold shift in each of their 4 rows, and rstd is stored as row 0 of tile 0.
    _welfords_exchange_lanes_to_row0_<false /* RELOAD_SLOT */>();
#pragma GCC unroll 8
    for (std::uint32_t quad = 0; quad < WELFORDS_QUADS_PER_TILE; ++quad) {
        // Rows 4 * quad .. 4 * quad + 3 of faces 0 and 1, then of faces 2 and 3.
        const std::uint32_t base = WELFORDS_TILE_STRIDE +
                                   ((quad / WELFORDS_QUADS_PER_FACE_PAIR) * WELFORDS_FACE_PAIR_STRIDE) +
                                   ((quad % WELFORDS_QUADS_PER_FACE_PAIR) * WELFORDS_QUAD_ROWS);
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + WELFORDS_LEFT_EVEN);
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + WELFORDS_LEFT_ODD);
        TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + WELFORDS_RIGHT_EVEN);
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + WELFORDS_RIGHT_ODD);
    }
}

/** @brief @ref welfords_exchange_combine followed by @ref welfords_exchange_slots_to_rows. */
template <std::uint32_t C, bool ACCURATE_RSQRT>
inline void welfords_exchange_combine_to_rows(const std::uint32_t eps_bits) {
    welfords_exchange_combine<C, ACCURATE_RSQRT>(eps_bits);
    welfords_exchange_slots_to_rows();
}

}  // namespace sfpu
}  // namespace ckernel
