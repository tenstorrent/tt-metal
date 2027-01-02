// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "noc_parameters.h"
#include "api/debug/assert.h"

// On a package of several Quasar dies sharing one NOC coordinate space (QSR3.A2), a multicast must stay within one
// die. The host defines NOC_DIE_* only for such a package: die d has worker rows
// [NOC_DIE_FIRST_WORKER_ROW + d * NOC_DIE_ROW_PITCH, + NOC_DIE_WORKER_ROWS). Single-die devices compile this out.
//
// When the multicast rectangle in dest_addr covers more than one die, calls
// issue(die_dest_addr, die_num_dests, die_has_sender) once per die, with the rectangle clipped to that die's worker
// rows and num_dests split so the pieces add up to the caller's; a piece with no destinations is skipped. Returns
// false, issuing nothing, otherwise.
template <typename IssueFn>
inline __attribute__((always_inline)) bool noc_multicast_split_per_die(
    uint32_t noc, uint64_t dest_addr, uint32_t num_dests, bool src_include, IssueFn issue) {
#if defined(NOC_DIE_ROW_PITCH)
    const uint32_t start_y = NOC_MCAST_ADDR_START_Y(dest_addr);
    const uint32_t end_y = NOC_MCAST_ADDR_END_Y(dest_addr);
    const uint32_t start_x = NOC_MCAST_ADDR_START_X(dest_addr);
    const uint32_t end_x = NOC_MCAST_ADDR_END_X(dest_addr);
    const uint32_t lo_y = start_y < end_y ? start_y : end_y;
    const uint32_t hi_y = start_y < end_y ? end_y : start_y;
    auto die_of = [](uint32_t y) {
        return y < NOC_DIE_FIRST_WORKER_ROW ? 0u : (y - NOC_DIE_FIRST_WORKER_ROW) / NOC_DIE_ROW_PITCH;
    };
    const uint32_t first_die = die_of(lo_y);
    const uint32_t last_die = die_of(hi_y);
    if (first_die == last_die) {
        return false;
    }

    const uint32_t lo_x = start_x < end_x ? start_x : end_x;
    const uint32_t hi_x = start_x < end_x ? end_x : start_x;
    const uint32_t width = hi_x - lo_x + 1;
    const bool sender_in_x = lo_x <= my_x[noc] && my_x[noc] <= hi_x;
    const uint64_t y_fields = NOC_MULTICAST_ADDR(0, NOC_NODE_ID_MASK, 0, NOC_NODE_ID_MASK, 0);
    [[maybe_unused]] uint32_t total_dests = 0;
    for (uint32_t die = first_die; die <= last_die; die++) {
        const uint32_t die_first_row = NOC_DIE_FIRST_WORKER_ROW + (die * NOC_DIE_ROW_PITCH);
        const uint32_t y0 = lo_y > die_first_row ? lo_y : die_first_row;
        const uint32_t die_last_row = die_first_row + NOC_DIE_WORKER_ROWS - 1;
        const uint32_t y1 = hi_y < die_last_row ? hi_y : die_last_row;
        if (y0 > y1) {
            continue;
        }
        const bool has_sender = sender_in_x && y0 <= my_y[noc] && my_y[noc] <= y1;
        const uint32_t die_dests = (width * (y1 - y0 + 1)) - ((has_sender && !src_include) ? 1 : 0);
        if (die_dests == 0) {
            continue;  // The piece holds only the sender, which this multicast does not write.
        }
        // Keep the caller's orientation: start_y stays the end of the rectangle it was.
        const uint64_t die_y =
            start_y <= end_y ? NOC_MULTICAST_ADDR(0, y0, 0, y1, 0) : NOC_MULTICAST_ADDR(0, y1, 0, y0, 0);
        issue((dest_addr & ~y_fields) | die_y, die_dests, has_sender);
        total_dests += die_dests;
    }
    ASSERT(total_dests == num_dests);
    return true;
#else
    return false;
#endif
}
