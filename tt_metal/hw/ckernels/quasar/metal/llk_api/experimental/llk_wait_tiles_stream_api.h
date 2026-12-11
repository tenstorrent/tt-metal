// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_id.h"
#include "llk_assert.h"
#include "llk_io_unpack.h"

/*************************************************************************
 * LLK WAIT TILES, UNPACK STREAM ONLY
 *************************************************************************/

/**
 * @brief Waits for num_tiles in the incoming dataflow buffer on the unpack thread's Tensix instruction stream only.
 *
 * The WAIT_TILES of llk_wait_tiles without its wait_sync_idle(): the unpack instructions issued after this call are
 * held until the tiles have arrived, but the RISC-V returns at once. llk_wait_tiles also holds the RISC-V until every
 * unpack issued before the wait has gone, so that RISC-V reads of the entries are safe, which drains the instruction
 * stream at every wait. Use this one only where the thread reads nothing of the waited entries itself, and every use
 * of them is an unpack issued after this call.
 *
 * @param dfb_id: Dataflow Buffer ID, values = [0-31]
 * @param num_tiles: Number of tiles to wait for in dataflow buffer
 * @note Unpack thread only. A wait followed by no unpack of the buffer before its pop does not order the pop
 *       (TEN-4746): as with llk_wait_tiles, an unpack of the buffer must come in between.
 */
template <dfb::AccessPattern Pap = dfb::AccessPattern::UNKNOWN, dfb::AccessPattern Cap = dfb::AccessPattern::UNKNOWN>
inline void llk_wait_tiles_stream(const std::int32_t dfb_id, const std::uint32_t num_tiles) {
    static_assert(ckernel::TRISC_ID == 0, "llk_wait_tiles_stream gates the unpack thread's instruction stream");
    LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(dfb_id);
    LLK_ASSERT(
        dfb_op_is_whole_share(local_dfb_interface, num_tiles),
        "llk_wait_tiles_stream: an op on a BLOCKED ring must move this hart's whole share");
    if (dfb_op_is_split<Pap, Cap, false>(local_dfb_interface)) {
        // Split: the block belongs to every counter, wait for each one's share.
        const std::uint32_t per_tc = num_tiles / local_dfb_interface.num_tcs_to_rr;
        for (std::uint8_t i = 0; i < local_dfb_interface.num_tcs_to_rr; i++) {
            TT_WAIT_TILES(
                ckernel::p_stall::STALL_UNPACK,
                per_tc,
                dfb::get_counter_id(local_dfb_interface.tc_slots[i].packed_tile_counter));
        }
    } else {
        TT_WAIT_TILES(
            ckernel::p_stall::STALL_UNPACK,
            num_tiles,
            dfb::get_counter_id(local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].packed_tile_counter));
    }
    // TEN-4746: arm this dfb; a real unpack (UNPACR) on it must clear this before the matching pop.
    LLK_TDMA_GUARD_NOTE_WAIT(dfb_id);
}
