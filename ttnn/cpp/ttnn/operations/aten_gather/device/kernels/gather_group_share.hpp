// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Perf 2 / I6 (graduated from perf_experiments/group_shared_stage): the group-shared stage's per-block description and
// its slice push, shared by the reader (NCRISC, NoC0) and the writer (BRISC, NoC1: split pushes).
//
// A group = the participants [p0, p1) (walk positions; common RT arg p = that core's NoC xy, x | y << 16) of one block
// key whose cb_stage slot is fresh. The first participant holds the key in slot first_slot (it may have started in an
// earlier key), every other participant in slot 0. This core's slice is the bytes [off, off + bytes) of the slot
// (units [u0, u0 + nu)); mask bit i (participant p0 + i) set = that peer's copy goes on NoC1 (the writer), clear =
// NoC0.
//
// Raw NoC (helper bypass, justification): ttnn.Mcast / McastArgs binds ONE sender per receiver group and partitions the
// receivers into EQUAL consecutive groups; here every member of a group sends (an all-gather of slices) and the groups
// are unequal walk ranges (sort_values: 8 x 10, 14, 16 cores), so each slice push is noc_async_write + one write
// barrier
// + noc_semaphore_inc per peer.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "aten_gather_args.hpp"

struct GsBlock {
    static constexpr uint32_t MASK_WORDS = ::aten_gather::GS_MASK_WORDS;  // groups of <= 128 participants
    static constexpr uint32_t WORDS = ::aten_gather::GS_BLOCK_WORDS;      // the scalars below, then the mask
    uint32_t p0, p1, first_slot, u0, nu, off, bytes;
    uint32_t mask[MASK_WORDS];

    // The block whose words start at per-core arg `a` (word offsets: aten_gather_args.hpp gs_block).
    static GsBlock load(uint32_t a) {
        namespace word = ::aten_gather::gs_block;
        GsBlock b;
        b.p0 = get_arg_val<uint32_t>(a + word::P0);
        b.p1 = get_arg_val<uint32_t>(a + word::P1);
        b.first_slot = get_arg_val<uint32_t>(a + word::FIRST_SLOT);
        b.u0 = get_arg_val<uint32_t>(a + word::U0);
        b.nu = get_arg_val<uint32_t>(a + word::NU);
        b.off = get_arg_val<uint32_t>(a + word::OFF);
        b.bytes = get_arg_val<uint32_t>(a + word::BYTES);
        for (uint32_t m = 0; m < MASK_WORDS; ++m) {
            b.mask[m] = get_arg_val<uint32_t>(a + word::MASK + m);
        }
        return b;
    }
    bool shared() const { return p1 - p0 >= 2; }
    // which = 0: the peers with a clear mask bit; 1: set; 2: every peer
    bool mine(uint32_t p, uint32_t which) const {
        if (which == 2) {
            return true;
        }
        const uint32_t i = p - p0;
        return ((mask[i >> 5] >> (i & 31)) & 1u) == which;
    }
};

// Push this core's landed slice (at src_slot + off) to the selected peers' slots, wait for the acks, then count it on
// each such peer's slot semaphore. Only waits on this RISC's own write acks.
template <uint32_t which, typename NocT>
FORCE_INLINE void gs_push_slice(
    const NocT& noc,
    const GsBlock& gb,
    uint32_t me,
    uint32_t src_slot,
    uint32_t stage_base,
    uint32_t stage_page_bytes,
    uint32_t sem0,
    uint32_t noc_table) {  // common-arg slot of walk position 0's NoC xy
    const uint32_t noc_id = noc.get_noc_id();
    bool any = false;
    if (gb.bytes != 0) {
        for (uint32_t p = gb.p0; p < gb.p1; ++p) {
            if (p == me || !gb.mine(p, which)) {
                continue;
            }
            const uint32_t xy = get_common_arg_val<uint32_t>(noc_table + p);
            const uint32_t dst_slot = p == gb.p0 ? gb.first_slot : 0;
            noc_async_write(
                src_slot + gb.off,
                get_noc_addr(xy & 0xFFFF, xy >> 16, stage_base + dst_slot * stage_page_bytes + gb.off, noc_id),
                gb.bytes,
                noc_id);
            any = true;
        }
        if (any) {
            noc_async_write_barrier(noc_id);  // the copies landed before they are counted
        }
    }
    for (uint32_t p = gb.p0; p < gb.p1; ++p) {
        if (p == me || !gb.mine(p, which)) {
            continue;
        }
        const uint32_t xy = get_common_arg_val<uint32_t>(noc_table + p);
        const uint32_t dst_slot = p == gb.p0 ? gb.first_slot : 0;
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(sem0 + dst_slot), noc_id), 1, noc_id);
    }
}
