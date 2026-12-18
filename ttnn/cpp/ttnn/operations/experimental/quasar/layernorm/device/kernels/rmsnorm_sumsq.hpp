// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Sum of squares along the rows of a Dest tile, for RMS norm: compute-kernel entry points over the vector-unit
// code in the LLK (ckernel_sfpu_sum_of_squares.h). They emit code on the math thread only.
//
// The input tile is unpacked transposed, so a Dest row holds one input column and each of the 32 lanes of a
// vector register follows one tensor row. The running sums stay in vector-unit registers between calls: no
// other vector-unit op may run between init / clear and the finalize of a row.
//
//   rmsnorm_sumsq::init()                         address mode for the loads, then clear
//   rmsnorm_sumsq::clear()                        sums = 0
//   rmsnorm_sumsq::update(dst)                    fold all 32 Dest rows of tile dst
//   rmsnorm_sumsq::update_rows(dst, n)            fold Dest rows [0, n) of tile dst
//   rmsnorm_sumsq::update_sum(dst)                add all 32 Dest rows of tile dst as they are (no squaring)
//   rmsnorm_sumsq::finalize_to_row<N>(dst)        sums / N -> row 0 of tile dst (rows 1-3 zeroed), the layout
//                                                 welford_finalize_to_row gives the variance tile
//   rmsnorm_sumsq::finalize_to_slot<N>(dst, slot) sums / N -> the 4-row slot `slot` of tile dst, in register
//                                                 layout, as welford_finalize_to_face; N = 1 stores the sums
// N is a compile-time sample count.

#include <cstdint>

#include "api/compute/common_globals.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_sum_of_squares.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#endif

namespace rmsnorm_sumsq {

/** @brief Zero the running sums. */
ALWI void clear() { MATH((ckernel::sfpu::sum_of_squares_clear())); }

/** @brief Set up the vector unit for the calls below and zero the running sums. Records nothing for replay. */
ALWI void init() {
    MATH((::_llk_math_eltwise_sfpu_init_()));
    clear();
}

/** @brief Fold Dest rows [0, num_rows) of tile dst_idx into the running sums; num_rows <= 32. */
ALWI void update_rows([[maybe_unused]] std::uint32_t dst_idx, [[maybe_unused]] std::uint32_t num_rows) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::sum_of_squares_update_rows, dst_idx, VectorMode::RC_custom, num_rows)));
}

/** @brief Fold all 32 Dest rows of tile dst_idx into the running sums. */
ALWI void update([[maybe_unused]] std::uint32_t dst_idx) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::sum_of_squares_update_tile, dst_idx, VectorMode::RC_custom)));
}

/**
 * @brief Add all 32 Dest rows of tile dst_idx, as they are, to the running sums: for a tile that already holds
 *        squares (the split-row kernel's accumulated x^2 tile).
 */
ALWI void update_sum([[maybe_unused]] std::uint32_t dst_idx) {
    MATH(
        (_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::sum_of_squares_add_tile, dst_idx, VectorMode::RC_custom)));
}

/**
 * @brief Write sums / N as row 0 of tile dst_idx, rows 1-3 zero; ends the running state.
 * @tparam N: Sample count (the logical width for a mean of squares).
 */
template <std::uint32_t N>
ALWI void finalize_to_row([[maybe_unused]] std::uint32_t dst_idx) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::sum_of_squares_store_row<N>, dst_idx, VectorMode::RC_custom)));
}

/**
 * @brief Write sums / N to the 4-row slot `slot` (0..15) of tile dst_idx in register layout; ends the running
 *        state.
 */
template <std::uint32_t N>
ALWI void finalize_to_slot([[maybe_unused]] std::uint32_t dst_idx, [[maybe_unused]] std::uint32_t slot) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::sum_of_squares_store_slot<N>, dst_idx, VectorMode::RC_custom, slot)));
}

}  // namespace rmsnorm_sumsq
