// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Sum of squares along the rows of a Dest tile, in the vector unit, for RMS norm.
//
// The input tile is unpacked transposed, so a Dest row holds one input column and each of the 32 lanes of a
// vector register follows one tensor row. Per Dest row the routine issues one multiply-add, acc += x * x.
// The running sums stay in LREG4 / LREG5 between calls (rows alternate between the two, so consecutive
// multiply-adds do not wait on each other); LREG0-3 hold the four Dest rows being folded and LREG6 the scale.
// No other vector-unit op may run between init / clear and the finalize of a row.
//
// Compute-kernel entry points (they emit code on the math thread only):
//   rmsnorm_sumsq::init()                         address mode for the loads, then clear
//   rmsnorm_sumsq::clear()                        sums = 0
//   rmsnorm_sumsq::update(dst)                    fold all 32 Dest rows of tile dst
//   rmsnorm_sumsq::update_rows(dst, n)            fold Dest rows [0, n) of tile dst
//   rmsnorm_sumsq::update_sum(dst)                add all 32 Dest rows of tile dst as they are (no squaring)
//   rmsnorm_sumsq::finalize_to_row<N>(dst)        sums / N -> row 0 of tile dst (rows 1-3 zeroed), the layout
//                                                 welford_finalize_to_row gives the variance tile
//   rmsnorm_sumsq::finalize_to_slot<N>(dst, slot) sums / N -> the 4-row slot `slot` of tile dst, in register
//                                                 layout, as welford_finalize_to_face; N = 1 stores the sums
//   rmsnorm_sumsq::accumulate_slot(dst, slot)     sums += the slot `slot` of tile dst (a value another compute
//                                                 unit stored with finalize_to_slot)
// Combining partial statistics: clear(), accumulate_slot() once per partial tile, finalize_to_row<N total>().
// N is a compile-time sample count: 1 / N is a compile-time fp32 constant loaded as two 16-bit immediates.

#include <cstdint>

#include "api/compute/common_globals.h"

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"

namespace rmsnorm_sumsq::detail {

#define RMSNORM_SUMSQ_INLINE __attribute__((always_inline)) inline

constexpr std::uint32_t ACC0 = p_sfpu::LREG4;   // sum over even Dest rows
constexpr std::uint32_t ACC1 = p_sfpu::LREG5;   // sum over odd Dest rows
constexpr std::uint32_t SCALE = p_sfpu::LREG6;  // 1 / N in finalize

// Dest geometry of a 32x32 tile, in Dest rows: 16-datum face rows, the right face 16 rows after the left one,
// the lower face pair 32 rows after the upper one.
constexpr std::uint32_t FACE_ROWS = FACE_R_DIM;
constexpr std::uint32_t QUAD_ROWS = 4;
constexpr std::uint32_t QUADS_PER_TILE = TILE_R_DIM / QUAD_ROWS;
constexpr std::uint32_t LEFT_EVEN = p_sfpu::col_offset::EVEN_COL;
constexpr std::uint32_t LEFT_ODD = p_sfpu::col_offset::ODD_COL;
constexpr std::uint32_t RIGHT_EVEN = FACE_ROWS + p_sfpu::col_offset::EVEN_COL;
constexpr std::uint32_t RIGHT_ODD = FACE_ROWS + p_sfpu::col_offset::ODD_COL;

// Dest address of tile row 4 * Q.
constexpr std::uint32_t quad_base(const std::uint32_t q) {
    return ((q / (FACE_ROWS / QUAD_ROWS)) * 2 * FACE_ROWS) + ((q % (FACE_ROWS / QUAD_ROWS)) * QUAD_ROWS);
}

RMSNORM_SUMSQ_INLINE void clear() {
    TTI_SFPLOADI(ACC0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ACC1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

// Tile rows 4Q..4Q+3 -> LREG0-3. SFPTRANSP also permutes LREG4-7; the second one restores them.
template <std::uint32_t Q>
RMSNORM_SUMSQ_INLINE void load_quad() {
    constexpr std::uint32_t BASE = quad_base(Q);
    TTI_SFPTRANSP;
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, BASE + LEFT_EVEN);
    TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, BASE + LEFT_ODD);
    TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, BASE + RIGHT_EVEN);
    TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, BASE + RIGHT_ODD);
    TTI_SFPTRANSP;
}

// acc += x * x for the first `rows` (1..4) rows of the loaded quad.
RMSNORM_SUMSQ_INLINE void fold_quad(const std::uint32_t rows) {
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG0, ACC0, ACC0, 0 /* instr_mod1 */);
    if (rows > 1) {
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG1, ACC1, ACC1, 0 /* instr_mod1 */);
    }
    if (rows > 2) {
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, ACC0, ACC0, 0 /* instr_mod1 */);
    }
    if (rows > 3) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG3, ACC1, ACC1, 0 /* instr_mod1 */);
    }
}

// acc += x for the four rows of the loaded quad.
RMSNORM_SUMSQ_INLINE void sum_quad() {
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, ACC0, ACC0, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, ACC1, ACC1, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, ACC0, ACC0, 0 /* instr_mod1 */);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, ACC1, ACC1, 0 /* instr_mod1 */);
}

// All 32 Dest rows of the tile, summed as they are.
template <std::uint32_t Q = 0>
RMSNORM_SUMSQ_INLINE void sum_all_rows() {
    if constexpr (Q < QUADS_PER_TILE) {
        load_quad<Q>();
        sum_quad();
        sum_all_rows<Q + 1>();
    }
}

// Quads Q.. of the tile, rows [0, num_rows). Unrolled: each quad addresses Dest with its own immediate.
template <std::uint32_t Q = 0>
RMSNORM_SUMSQ_INLINE void fold_rows(const std::uint32_t num_rows) {
    if constexpr (Q < QUADS_PER_TILE) {
        constexpr std::uint32_t LO = Q * QUAD_ROWS;
        if (num_rows > LO) {
            load_quad<Q>();
            fold_quad(num_rows - LO >= QUAD_ROWS ? QUAD_ROWS : num_rows - LO);
        }
        fold_rows<Q + 1>(num_rows);
    }
}

// ACC0 = (ACC0 + ACC1) / N. N = 1 leaves the plain sum.
template <std::uint32_t N>
RMSNORM_SUMSQ_INLINE void scale_sum() {
    static_assert(N > 0, "rmsnorm_sumsq: the sample count must be positive");
    TTI_SFPADD(ACC0, p_sfpu::LCONST_1, ACC1, ACC0, 0 /* instr_mod1 */);
    if constexpr (N > 1) {
        constexpr std::uint32_t BITS = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(N));
        TTI_SFPLOADI(SCALE, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
        TTI_SFPLOADI(SCALE, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFF);
        TTI_SFPMUL(ACC0, SCALE, p_sfpu::LCONST_0, ACC0, 0 /* instr_mod1 */);
    }
}

template <std::uint32_t N>
RMSNORM_SUMSQ_INLINE void store_row() {
    scale_sum<N>();
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP;  // lane values -> tile row 0 across LREG4-7
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, LEFT_EVEN);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, LEFT_ODD);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, RIGHT_EVEN);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, RIGHT_ODD);
}

template <std::uint32_t N>
RMSNORM_SUMSQ_INLINE void store_slot(const std::uint32_t slot) {
    scale_sum<N>();
    TT_SFPSTORE(ACC0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, slot * QUAD_ROWS);
}

RMSNORM_SUMSQ_INLINE void add_slot(const std::uint32_t slot) {
    TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, slot * QUAD_ROWS);
    TTI_SFPADD(ACC0, p_sfpu::LCONST_1, p_sfpu::LREG0, ACC0, 0 /* instr_mod1 */);
}

// Runs `body` with the Dest base on tile dst_idx, as _llk_math_eltwise_unary_sfpu_params_ does.
template <typename F>
RMSNORM_SUMSQ_INLINE void on_tile(const std::uint32_t dst_idx, F&& body) {
    ::_llk_math_eltwise_sfpu_start_(dst_idx);
    body();
    ::_llk_math_eltwise_sfpu_done_();
}

}  // namespace rmsnorm_sumsq::detail
#endif  // TRISC_MATH

namespace rmsnorm_sumsq {

/** @brief Zero the running sums. */
ALWI void clear() { MATH((detail::clear())); }

/** @brief Set up the vector unit for the calls below and zero the running sums. Records nothing for replay. */
ALWI void init() {
    MATH((::_llk_math_eltwise_sfpu_init_()));
    clear();
}

/** @brief Fold Dest rows [0, num_rows) of tile dst_idx into the running sums; num_rows <= 32. */
ALWI void update_rows([[maybe_unused]] std::uint32_t dst_idx, [[maybe_unused]] std::uint32_t num_rows) {
    MATH((detail::on_tile(dst_idx, [num_rows]() __attribute__((always_inline)) { detail::fold_rows(num_rows); })));
}

/** @brief Fold all 32 Dest rows of tile dst_idx into the running sums. */
ALWI void update([[maybe_unused]] std::uint32_t dst_idx) {
    MATH((detail::on_tile(dst_idx, []() __attribute__((always_inline)) { detail::fold_rows(TILE_R_DIM); })));
}

/**
 * @brief Add all 32 Dest rows of tile dst_idx, as they are, to the running sums: for a tile that already holds
 *        squares (the split-row kernel's accumulated x^2 tile).
 */
ALWI void update_sum([[maybe_unused]] std::uint32_t dst_idx) {
    MATH((detail::on_tile(dst_idx, []() __attribute__((always_inline)) { detail::sum_all_rows(); })));
}

/**
 * @brief Write sums / N as row 0 of tile dst_idx, rows 1-3 zero; ends the running state.
 * @tparam N: Sample count (the logical width for a mean of squares).
 */
template <std::uint32_t N>
ALWI void finalize_to_row([[maybe_unused]] std::uint32_t dst_idx) {
    MATH((detail::on_tile(dst_idx, []() __attribute__((always_inline)) { detail::store_row<N>(); })));
}

/**
 * @brief Write sums / N to the 4-row slot `slot` (0..15) of tile dst_idx in register layout.
 * @note Leaves the scaled value in LREG4 and LREG5 unchanged, so the running state is no longer the sums.
 */
template <std::uint32_t N>
ALWI void finalize_to_slot([[maybe_unused]] std::uint32_t dst_idx, [[maybe_unused]] std::uint32_t slot) {
    MATH((detail::on_tile(dst_idx, [slot]() __attribute__((always_inline)) { detail::store_slot<N>(slot); })));
}

/** @brief Add the slot `slot` (0..15) of tile dst_idx, in register layout, to the running sums. */
ALWI void accumulate_slot([[maybe_unused]] std::uint32_t dst_idx, [[maybe_unused]] std::uint32_t slot) {
    MATH((detail::on_tile(dst_idx, [slot]() __attribute__((always_inline)) { detail::add_slot(slot); })));
}

}  // namespace rmsnorm_sumsq
