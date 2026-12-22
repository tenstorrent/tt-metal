// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"

/*************************************************************************
 * LLK DEST TILE CHAIN: Dest handed from thread to thread a tile at a time
 *************************************************************************/

// The Dest synchronization of _llk_math_dest_section_done_ / _llk_pack_dest_semaphore_section_done_ hands a whole Dest
// section from the math thread to the pack thread and back. The chain hands over single Dest tiles instead, so that the
// threads work on tiles of one section at the same time: a tile goes from the thread that computes it to the packer,
// from the packer to the thread that writes its next start value (e.g. a bias row copied down the tile), and from there
// back to the thread that computes. The hand-overs are counts in three semaphores; a unit of each is one step of one
// tile, and the tiles of a section are taken in the same order by every thread.
//
// A thread that posts a semaphore initializes it ahead of its first post (_llk_dest_tile_chain_init_). Every unit
// posted is taken, so the semaphores are back at zero when the operation ends.

namespace ckernel::dest_tile_chain
{
// One unit a Dest tile, posted by the thread that computes it: the packer may read the tile, whose last result is
// written. Taken by the pack thread ahead of the tile's pack. A unit may also stand for a run of tiles that the packer
// packs one behind the other: it is then posted when the first tile's last result is written and behind the last
// instruction that computes any of the others, each of which the packer reads a whole tile's pack behind the one
// before it.
constexpr std::uint8_t ACC_DONE = 0;
// One unit a Dest tile, posted by the pack thread: the tile may be overwritten, the packer having read all of it. Taken
// by the thread that writes the tile's next start value. (The packer's Dest reads are not ordered against a later
// Dest write, so the unit follows the end of the tile's pack, not its PACR.)
constexpr std::uint8_t TILE_FREE = 2;
// One unit a Dest section, posted by the thread that writes start values: every tile of the section has its start
// value, written. Taken by the thread that computes ahead of its first instruction on the section. The id is
// MATH_PACK's: an operation runs the chain or the section hand-over, not both.
constexpr std::uint8_t HALF_READY = ckernel::trisc::semaphore::MATH_PACK;

// The most units ACC_DONE and TILE_FREE hold, and HALF_READY (a unit a Dest section); a post beyond it waits for a
// unit to be taken.
constexpr std::uint32_t max_units      = 15;
constexpr std::uint32_t max_half_units = 2;
} // namespace ckernel::dest_tile_chain

/**
 * @brief Sets a chain semaphore to zero units, with its maximum.
 *
 * @tparam SEMAPHORE: The semaphore, values = <dest_tile_chain::ACC_DONE/TILE_FREE/HALF_READY>
 * @note Call it once on the thread that POSTS SEMAPHORE, ahead of its first @ref _llk_dest_tile_chain_post_: no unit
 *       is then posted before the semaphore is set. With the chain on, the thread that computes does not call
 *       @ref _llk_math_pack_sync_init_, which sets HALF_READY's semaphore itself.
 */
template <std::uint8_t SEMAPHORE>
inline void _llk_dest_tile_chain_init_()
{
    static_assert(
        SEMAPHORE == ckernel::dest_tile_chain::ACC_DONE || SEMAPHORE == ckernel::dest_tile_chain::TILE_FREE ||
            SEMAPHORE == ckernel::dest_tile_chain::HALF_READY,
        "not a semaphore of the chain");
    constexpr std::uint32_t max =
        SEMAPHORE == ckernel::dest_tile_chain::HALF_READY ? ckernel::dest_tile_chain::max_half_units : ckernel::dest_tile_chain::max_units;
    TTI_SEMINIT(max, 0 /*init_value*/, 0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(SEMAPHORE));
}

/**
 * @brief Posts one unit of a chain semaphore.
 *
 * @tparam SEMAPHORE: The semaphore, values = <dest_tile_chain::ACC_DONE/TILE_FREE/HALF_READY>
 * @note The post is an instruction of the calling thread: issue it behind the instructions whose work the unit stands
 *       for, and behind a stall on their unit where the unit promises that their results are written.
 */
template <std::uint8_t SEMAPHORE>
inline void _llk_dest_tile_chain_post_()
{
    TTI_SEMPOST(0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(SEMAPHORE));
}

/**
 * @brief Takes one unit of a chain semaphore, waiting for it where there is none.
 *
 * @tparam SEMAPHORE: The semaphore, values = <dest_tile_chain::ACC_DONE/TILE_FREE/HALF_READY>
 * @tparam STALL_RES: The calling thread's resources that wait for the unit, a mask of p_stall::STALL_* values; the
 *         instructions of those resources issued behind this call run only once the unit is there.
 */
template <std::uint8_t SEMAPHORE, std::uint32_t STALL_RES>
inline void _llk_dest_tile_chain_take_()
{
    TTI_SEMWAIT(STALL_RES | ckernel::p_stall::STALL_SYNC, ckernel::p_stall::STALL_ON_ZERO, 0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(SEMAPHORE));
    TTI_SEMGET(0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(SEMAPHORE));
}

/**
 * @brief Takes one unit of a chain semaphore with the get alone, which waits where there is none.
 *
 * On Quasar a SEMGET of a semaphore at zero waits in its thread for a unit, and the thread's instructions behind it
 * wait with it. It is one instruction where @ref _llk_dest_tile_chain_take_ is two, for a thread that takes a unit a
 * tile and has no instruction to spare.
 *
 * @tparam SEMAPHORE: The semaphore, values = <dest_tile_chain::ACC_DONE/TILE_FREE/HALF_READY>
 * @note Every instruction of the thread behind this call waits for the unit, whatever its resource.
 */
template <std::uint8_t SEMAPHORE>
inline void _llk_dest_tile_chain_get_()
{
    TTI_SEMGET(0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(SEMAPHORE));
}
