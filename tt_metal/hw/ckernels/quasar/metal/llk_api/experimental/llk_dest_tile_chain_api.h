// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_trisc_common.h"
#include "llk_assert.h"
#ifdef TRISC_MATH
#include "experimental/llk_math_dest_tiles.h"
#endif
#ifdef TRISC_ISOLATE_SFPU
#include "experimental/llk_sfpu_bcast_rows.h"
#endif

/*************************************************************************
 * LLK DEST TILE CHAIN: the math thread's side, and the SFPU thread's row broadcast behind its load
 *************************************************************************/

// The Dest tile chain (llk_dest_tile_chain.h) hands Dest from thread to thread a tile at a time, by units of three
// semaphores. These are its functions that take neither an address in L1 nor a data format: the math thread's
// (llk_math_dest_tiles.h) and, of the SFPU thread's row broadcast (llk_sfpu_bcast_rows.h), those that follow the load
// of the rows. A function is defined on its own thread only.

#ifdef TRISC_MATH

/**
 * @brief Sets the math thread up for the Dest tile chain: ACC_DONE at zero units, the thread's Dest section base at
 * the register's start.
 *
 * @note Call it once, ahead of the thread's first @ref llk_dest_tile_chain_post or @ref llk_math_dest_tiles_post.
 *       Where the kernel's start-up has called @ref llk_math_pack_sync_init, that call has set the semaphore of
 *       HALF_READY, which the SFPU thread sets again (@ref _llk_sfpu_bcast_rows_init_): the SFPU thread must post no
 *       unit before it.
 */
TT_ALWAYS_INLINE void llk_math_dest_tiles_init() { _llk_math_dest_tiles_init_(); }

/**
 * @brief Holds the math thread's FPU instructions until every tile of its next Dest section has its start value, and
 * takes the section: a unit of HALF_READY.
 *
 * @note Call it ahead of a section's first instruction, in place of @ref llk_math_wait_for_dest_available, for a
 *       section whose unit the SFPU thread posts (@ref llk_sfpu_bcast_rows_done).
 */
TT_ALWAYS_INLINE void llk_math_dest_tiles_start() { _llk_math_dest_tiles_start_(); }

/**
 * @brief Posts one unit of a chain semaphore from the math thread: with ACC_DONE, hands one Dest tile to the pack
 * thread.
 *
 * @tparam SEMAPHORE: The semaphore, values = <dest_tile_chain::ACC_DONE>. The chain's other units are posted by the
 *         functions that do their work.
 * @note The unit says that the tile's last result is written, and the post waits for nothing: issue it behind the
 *       product that follows the tile's last one.
 */
template <std::uint8_t SEMAPHORE>
TT_ALWAYS_INLINE void llk_dest_tile_chain_post() {
    static_assert(
        SEMAPHORE == ckernel::dest_tile_chain::ACC_DONE,
        "llk_dest_tile_chain_post: the math thread posts ACC_DONE; TILE_FREE and HALF_READY belong to the pack and "
        "SFPU threads' functions");
    _llk_dest_tile_chain_post_<SEMAPHORE>();
}

/**
 * @brief Hands the tiles of the math thread's Dest section that are not handed over yet to the pack thread, with one
 * unit of ACC_DONE for all of them.
 *
 * @note Call it behind the section's last instruction and ahead of @ref llk_math_dest_tiles_start for the next
 *       section. The pack thread takes the unit for the first of these tiles and packs the others behind it.
 */
TT_ALWAYS_INLINE void llk_math_dest_tiles_post() { _llk_math_dest_tiles_post_(); }

#endif  // TRISC_MATH

#ifdef TRISC_ISOLATE_SFPU

namespace llk_dest_tile_chain_detail {
// The 32x32 tiles of the whole 16-bit Dest register, which the row broadcast names by their index.
constexpr std::uint32_t dest_tiles =
    ckernel::trisc::DEST_REGISTER_FULL_SIZE / (ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM);
}  // namespace llk_dest_tile_chain_detail

/**
 * @brief Points the SFPU thread's Dest counter at a Dest tile: the first tile that @ref llk_sfpu_bcast_rows_tile
 * writes.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit Dest
 *         only: the function is a template so that it is checked where it is called.
 * @param dest_tile_idx: The tile's index in the whole Dest register, values = 0 - 15
 * @note Call @ref _llk_sfpu_bcast_rows_init_ first.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_sfpu_bcast_rows_start(const std::uint32_t dest_tile_idx) {
    static_assert(!EN_32BIT_DEST, "llk_sfpu_bcast_rows_start: the row broadcast writes a 16-bit Dest");
    LLK_ASSERT(
        dest_tile_idx < llk_dest_tile_chain_detail::dest_tiles,
        "llk_sfpu_bcast_rows_start: dest_tile_idx exceeds the Dest register");
    _llk_sfpu_bcast_rows_start_(dest_tile_idx);
}

/**
 * @brief Copies one of the two loaded rows down every row of the Dest tile the SFPU thread's Dest counter stands at,
 * and moves the counter on to the next tile.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit Dest
 *         only: the function is a template so that it is checked where it is called.
 * @param row: The row of the last @ref _llk_sfpu_bcast_rows_load_ to copy, values = 0 - 1
 * @param take_free: The tile was packed since its last start value, or is being packed: the copy first takes a unit
 *        of TILE_FREE, which the pack thread posts once the packer has read all of the tile.
 * @note Between @ref llk_sfpu_bcast_rows_start and @ref llk_sfpu_bcast_rows_done, behind the load of the row. 32x32
 *       tiles only.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_sfpu_bcast_rows_tile(const std::uint32_t row, const bool take_free) {
    static_assert(!EN_32BIT_DEST, "llk_sfpu_bcast_rows_tile: the row broadcast writes a 16-bit Dest");
    LLK_ASSERT(row < llk_sfpu_bcast_rows_detail::rows, "llk_sfpu_bcast_rows_tile: a load holds two rows");
    _llk_sfpu_bcast_rows_tile_(row, take_free);
}

/**
 * @brief Says that a Dest section's tiles have their start values: posts a unit of HALF_READY once the SFPU has
 * written the thread's stores.
 *
 * @note Call it behind the last @ref llk_sfpu_bcast_rows_tile of a section. On the math thread,
 *       @ref llk_math_dest_tiles_start takes the unit.
 */
TT_ALWAYS_INLINE void llk_sfpu_bcast_rows_done() { _llk_sfpu_bcast_rows_done_(); }

/**
 * @brief Takes a unit of TILE_FREE for a Dest tile that the SFPU thread does not write: a tile that was packed and
 * gets no start value.
 *
 * @note The units come in the order the tiles were packed: take one for every packed tile, by this function or by
 *       @ref llk_sfpu_bcast_rows_tile with take_free.
 */
TT_ALWAYS_INLINE void llk_sfpu_bcast_rows_skip_tile() { _llk_sfpu_bcast_rows_skip_tile_(); }

#endif  // TRISC_ISOLATE_SFPU
