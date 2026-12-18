// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// Two-row SFPU loop bodies: one iteration reads and writes Dest rows 0 and 1, and the second row's
// store also advances Dest past both rows, so the body needs no separate TTINCRWC. That store names
// ADDR_MOD_2; unary SFPU sets addr_mod_base, so it reaches physical slot 6. ADDR_MOD_6 is invariant
// (Dest += 2) outside an op, so each op calls _sfpu_row_pair_enter_() before its loop to program the two
// rows' counter steps and _sfpu_row_pair_exit_() after it to restore the invariant.
//
// A throttled matmul (MM_THROTTLE > 0, the compute-kernel define ttnn's throttle_mm_perf sets) programs
// ADDR_MOD_6 itself. Under that define the body advances Dest explicitly and slot 6 is left alone.
#if defined(MM_THROTTLE) && MM_THROTTLE > 0
constexpr bool SFPU_ROW_PAIR_STORE_ADVANCES_DEST = false;
#else
constexpr bool SFPU_ROW_PAIR_STORE_ADVANCES_DEST = true;
#endif

// Dest counter steps per loop body: one sfpi row is two counter steps.
constexpr std::int16_t SFPU_ROW_PAIR_DEST_INCR = 4;

/**
 * @brief Programs the Dest increment the second-row store of a two-row body uses.
 *
 * @note Pair with @ref _sfpu_row_pair_exit_.
 */
inline void _sfpu_row_pair_enter_() {
    if constexpr (SFPU_ROW_PAIR_STORE_ADVANCES_DEST) {
        addr_mod_t{
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = SFPU_ROW_PAIR_DEST_INCR},
        }
            .set(ADDR_MOD_6);
    }
}

/**
 * @brief Restores the ADDR_MOD_6 invariant (Dest += 2) after a two-row loop.
 */
inline void _sfpu_row_pair_exit_() {
    if constexpr (SFPU_ROW_PAIR_STORE_ADVANCES_DEST) {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    }
}

/**
 * @brief Stores the second row of a two-row body.
 *
 * Unless MM_THROTTLE is set, the store also advances Dest past both rows. It may sit inside a v_if: a
 * store with every lane disabled still applies its address mode.
 *
 * @param value: The value to store to Dest row 1.
 * @note Use between @ref _sfpu_row_pair_enter_ and @ref _sfpu_row_pair_exit_; pair with
 *       @ref _sfpu_row_pair_end_ at the end of the body.
 */
sfpi_inline void _sfpu_row_pair_store_second_(const sfpi::vFloat value) {
    if constexpr (SFPU_ROW_PAIR_STORE_ADVANCES_DEST) {
        sfpi::dst_reg[1].mode(ADDR_MOD_2) = value;
    } else {
        sfpi::dst_reg[1] = value;
    }
}

/**
 * @brief Ends a two-row body: advances Dest past both rows when the second store did not.
 */
sfpi_inline void _sfpu_row_pair_end_() {
    if constexpr (!SFPU_ROW_PAIR_STORE_ADVANCES_DEST) {
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
