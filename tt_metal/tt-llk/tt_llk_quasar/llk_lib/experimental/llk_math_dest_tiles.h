// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "llk_dest_tile_chain.h"

/*************************************************************************
 * LLK MATH, DEST SECTIONS OF THE TILE CHAIN (the computing thread's side)
 *************************************************************************/

// The math thread's side of the Dest tile chain (llk_dest_tile_chain.h): the thread works on one Dest section at a
// time, takes the section when every tile of it has its start value (a unit of HALF_READY), and hands its tiles over
// by units of ACC_DONE. It addresses its sections itself: the Dest section base stays where the init leaves it.

/**
 * @brief Sets the math thread's Dest section to the first one and ACC_DONE to zero units.
 *
 * @note Call it once, in place of @ref _llk_math_pack_sync_init_: the thread that writes start values initializes
 *       HALF_READY, whose semaphore that function would set again.
 */
inline void _llk_math_dest_tiles_init_()
{
    _llk_dest_tile_chain_init_<ckernel::dest_tile_chain::ACC_DONE>();
    ckernel::trisc::_reset_dest_register_offset_();
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
}

/**
 * @brief Holds the math thread's instructions until every tile of its Dest section has its start value, and takes
 * the section.
 *
 * @note Call it ahead of a section's first instruction, in place of @ref _llk_math_wait_for_dest_available_.
 */
inline void _llk_math_dest_tiles_start_()
{
    _llk_dest_tile_chain_take_<ckernel::dest_tile_chain::HALF_READY, ckernel::p_stall::STALL_MATH>();
}

/**
 * @brief Hands the tiles of the math thread's Dest section that are not handed over yet to the pack thread, with ONE
 * unit of ACC_DONE for all of them, and leaves the thread's Dest section where it is.
 *
 * For a thread that addresses its sections itself (the Dest counter runs over the whole of Dest:
 * _llk_math_matmul_reuse_block_at_) and that posts the units of its other tiles itself as their last products are
 * issued. The unit does not wait for the math unit: the pack thread takes it for the first of these tiles and packs
 * the others in their order behind it (@ref _llk_pack_dest_tile_ with take = false), each a whole tile's pack behind
 * the one before.
 *
 * @note Call it behind the section's last instruction and AHEAD of any wait for another section's data (a wait for
 *       that data must not hold tiles the packer can take). Pair with @ref _llk_math_dest_tiles_start_.
 */
inline void _llk_math_dest_tiles_post_()
{
    _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::ACC_DONE>();
}
