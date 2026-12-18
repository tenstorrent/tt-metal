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
#include "ckernel_sfpu_welfords_exchange.h"
#include "llk_assert.h"
#include "sfpi.h"

// Sum of squares along the rows of Dest tiles, for a mean of squares (RMS norm).
//
// A Dest row is one sample of 32 lanes; per Dest row the fold issues one multiply-add, acc += x * x. The
// running sums stay in two registers between calls (rows alternate between the two, so consecutive
// multiply-adds do not wait on each other); LREG0-3 hold the four Dest rows being folded. No other
// vector-unit op may run between the clear and the store that ends a stream.
//
// The lane layout of the sums is the one of the Welford registers (@ref ckernel_sfpu_welfords.h), so a slot
// stored here has the layout of a Welford Face slot.

namespace ckernel {
namespace sfpu {

constexpr std::uint32_t SUM_OF_SQUARES_ACC0_REG = p_sfpu::LREG4;   // sum over even Dest rows
constexpr std::uint32_t SUM_OF_SQUARES_ACC1_REG = p_sfpu::LREG5;   // sum over odd Dest rows
constexpr std::uint32_t SUM_OF_SQUARES_SCALE_REG = p_sfpu::LREG6;  // 1 / N while a store scales the sum

#define SUM_OF_SQUARES_INLINE __attribute__((always_inline)) inline

/** @brief Zero the running sums. */
SUM_OF_SQUARES_INLINE void sum_of_squares_clear() {
    TTI_SFPLOADI(SUM_OF_SQUARES_ACC0_REG, sfpi::SFPLOADI_MOD0_FLOATB, WELFORDS_FP16B_ZERO /* imm16: 0.0f */);
    TTI_SFPLOADI(SUM_OF_SQUARES_ACC1_REG, sfpi::SFPLOADI_MOD0_FLOATB, WELFORDS_FP16B_ZERO /* imm16: 0.0f */);
}

/** @brief sums += x * x for the first `rows` (1..4) rows of the quad in LREG0-3. */
SUM_OF_SQUARES_INLINE void _sum_of_squares_fold_quad_(const std::uint32_t rows) {
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG0, SUM_OF_SQUARES_ACC0_REG, SUM_OF_SQUARES_ACC0_REG, 0 /* instr_mod1 */);
    if (rows > 1) {
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG1, SUM_OF_SQUARES_ACC1_REG, SUM_OF_SQUARES_ACC1_REG, 0 /* instr_mod1 */);
    }
    if (rows > 2) {
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, SUM_OF_SQUARES_ACC0_REG, SUM_OF_SQUARES_ACC0_REG, 0 /* instr_mod1 */);
    }
    if (rows > 3) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG3, SUM_OF_SQUARES_ACC1_REG, SUM_OF_SQUARES_ACC1_REG, 0 /* instr_mod1 */);
    }
}

/** @brief sums += x for the four rows of the quad in LREG0-3. */
SUM_OF_SQUARES_INLINE void _sum_of_squares_add_quad_() {
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, SUM_OF_SQUARES_ACC0_REG, SUM_OF_SQUARES_ACC0_REG, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, SUM_OF_SQUARES_ACC1_REG, SUM_OF_SQUARES_ACC1_REG, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, SUM_OF_SQUARES_ACC0_REG, SUM_OF_SQUARES_ACC0_REG, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, SUM_OF_SQUARES_ACC1_REG, SUM_OF_SQUARES_ACC1_REG, 0 /* instr_mod1 */);
}

/**
 * @brief Fold quads Q.. of the tile, rows [0, num_rows).
 * @note Unrolled at compile time because each quad addresses Dest with its own immediate.
 */
template <std::uint32_t Q = 0>
SUM_OF_SQUARES_INLINE void _sum_of_squares_fold_rows_(const std::uint32_t num_rows) {
    if constexpr (Q < WELFORDS_QUADS_PER_TILE) {
        constexpr std::uint32_t LO = Q * WELFORDS_QUAD_ROWS;
        if (num_rows > LO) {
            _welfords_load_quad_<Q / WELFORDS_QUADS_PER_FACE_PAIR /* I */, Q % WELFORDS_QUADS_PER_FACE_PAIR /* J */>();
            _sum_of_squares_fold_quad_(num_rows - LO >= WELFORDS_QUAD_ROWS ? WELFORDS_QUAD_ROWS : num_rows - LO);
        }
        _sum_of_squares_fold_rows_<Q + 1>(num_rows);
    }
}

/** @brief Add quads Q.. of the tile to the sums, as they are. */
template <std::uint32_t Q = 0>
SUM_OF_SQUARES_INLINE void _sum_of_squares_add_quads_() {
    if constexpr (Q < WELFORDS_QUADS_PER_TILE) {
        _welfords_load_quad_<Q / WELFORDS_QUADS_PER_FACE_PAIR /* I */, Q % WELFORDS_QUADS_PER_FACE_PAIR /* J */>();
        _sum_of_squares_add_quad_();
        _sum_of_squares_add_quads_<Q + 1>();
    }
}

/**
 * @brief ACC0 = (ACC0 + ACC1) / N; N = 1 leaves the plain sum.
 * @note 1 / N is a compile-time fp32 constant, loaded as two 16-bit immediates.
 */
template <std::uint32_t N>
SUM_OF_SQUARES_INLINE void _sum_of_squares_scale_() {
    static_assert(N > 0, "sum_of_squares: the sample count must be positive");
    TTI_SFPADD(
        SUM_OF_SQUARES_ACC0_REG,
        p_sfpu::LCONST_1,
        SUM_OF_SQUARES_ACC1_REG,
        SUM_OF_SQUARES_ACC0_REG,
        0 /* instr_mod1 */);
    if constexpr (N > 1) {
        constexpr std::uint32_t BITS = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(N));
        TTI_SFPLOADI(SUM_OF_SQUARES_SCALE_REG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> WELFORDS_FP32_HI16_SHIFT);
        TTI_SFPLOADI(SUM_OF_SQUARES_SCALE_REG, sfpi::SFPLOADI_MOD0_LOWER, BITS & WELFORDS_FP32_LO16_MASK);
        TTI_SFPMUL(
            SUM_OF_SQUARES_ACC0_REG,
            SUM_OF_SQUARES_SCALE_REG,
            p_sfpu::LCONST_0,
            SUM_OF_SQUARES_ACC0_REG,
            0 /* instr_mod1 */);
    }
}

/** @brief Fold all 32 Dest rows of the current tile into the running sums: sums += x * x. */
SUM_OF_SQUARES_INLINE void sum_of_squares_update_tile() { _sum_of_squares_fold_rows_(TILE_R_DIM); }

/** @brief Fold Dest rows [0, num_rows) of the current tile into the running sums; num_rows <= 32. */
SUM_OF_SQUARES_INLINE void sum_of_squares_update_rows(const std::uint32_t num_rows) {
    LLK_ASSERT(num_rows <= TILE_R_DIM, "sum_of_squares: num_rows past the last row of the tile");
    _sum_of_squares_fold_rows_(num_rows);
}

/**
 * @brief Add all 32 Dest rows of the current tile, as they are, to the running sums: for a tile that already
 *        holds squares.
 */
SUM_OF_SQUARES_INLINE void sum_of_squares_add_tile() { _sum_of_squares_add_quads_(); }

/**
 * @brief Write sums / N as row 0 of the current tile, rows 1-3 zero (the Row layout of the Welford finalize);
 *        ends the stream.
 * @tparam N: Sample count; 1 stores the plain sums.
 */
template <std::uint32_t N>
SUM_OF_SQUARES_INLINE void sum_of_squares_store_row() {
    _sum_of_squares_scale_<N>();
    _welfords_exchange_lanes_to_row0_<false /* RELOAD_SLOT */>();
}

/**
 * @brief Write sums / N to the 4-row slot `slot` of the current tile in register layout (a Welford Face
 *        slot); ends the stream.
 * @tparam N: Sample count; 1 stores the plain sums.
 * @param slot: Slot of the tile, 0..15; slot s is Dest rows 4s..4s+3.
 */
template <std::uint32_t N>
SUM_OF_SQUARES_INLINE void sum_of_squares_store_slot(const std::uint32_t slot) {
    LLK_ASSERT(slot < WELFORDS_NUM_GROUPS, "sum_of_squares: slot past the last slot of the tile");
    _sum_of_squares_scale_<N>();
    TT_SFPSTORE(
        SUM_OF_SQUARES_ACC0_REG, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, slot << WELFORDS_GROUP_SHIFT);
}

/**
 * @brief Combine the units' sums of squares: Dest tile t holds unit t's sum in its mean slot (slot 0, as
 *        @ref sum_of_squares_store_slot with N = 1 stores it).
 * @tparam C: Number of units, 2..4.
 * @tparam N: Samples of the whole row, all units together.
 * @tparam ACCURATE_RSQRT: true runs the refined reciprocal square root, false the approximate one; the same
 *         choice @ref calculate_rsqrt makes from the Dest width and the approximation mode.
 * @param eps_bits: fp32 bits of the epsilon added to the mean of squares.
 * @note Leaves rstd = rsqrt(sum / N + eps) as row 0 of tile 0, rows 1-3 zero.
 * @note Call @ref rsqrt_init with the matching approximation mode first.
 * @note On Quasar the scoreboard does not cover a Dest reload in the instruction right after a store to the
 *       same slot. The mean of squares stays in a register through the rsqrt, so nothing is parked, and the
 *       reload of rstd comes three instructions after its store.
 */
template <std::uint32_t C, std::uint32_t N, bool ACCURATE_RSQRT>
inline void sum_of_squares_exchange_combine_to_row(const std::uint32_t eps_bits) {
    static_assert(C >= 2 && C <= WELFORDS_EXCHANGE_MAX_UNITS, "one Dest tile per unit");
    static_assert(N > 0, "sum_of_squares: the sample count must be positive");
    constexpr std::uint32_t T = WELFORDS_TILE_STRIDE / 2;  // dst_reg index of the next tile
    {
        sfpi::vFloat ms = sfpi::dst_reg[0];
#pragma GCC unroll 4
        for (std::uint32_t t = 1; t < C; ++t) {
            sfpi::vFloat sum_t = sfpi::dst_reg[t * T];
            ms = ms + sum_t;
        }
        const sfpi::vFloat inv_n = 1.0f / static_cast<float>(N);
        ms = ms * inv_n;
        const sfpi::vFloat eps = __builtin_bit_cast(float, eps_bits);
        ms = ms + eps;
        sfpi::vFloat rstd;
        if constexpr (ACCURATE_RSQRT) {
            rstd = _sfpu_rsqrt_body_(ms);
        } else {
            rstd = sfpi::approx_recip(sfpi::approx_sqrt(ms));
        }
        sfpi::dst_reg[0] = rstd;
    }
    _welfords_exchange_lanes_to_row0_<true /* RELOAD_SLOT */>();
}

#undef SUM_OF_SQUARES_INLINE

}  // namespace sfpu
}  // namespace ckernel
