// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Perf 2 / I7 (graduated from perf_experiments/col_select_pickers): the row stage's group description and slice push
// (reader NoC0 / writer NoC1).
//
// A group = walk positions [p0, p1) (common RT arg p = that core's NoC xy, x | y << 16) owning one x tile row whose
// cb_stage slot is fresh on each of them. The first participant holds the row in slot first_slot (its range may start
// in an earlier row), every other one in slot 0. This core's slice is tiles [t0, t1) of the row (read_bytes of each,
// `stride` apart in the slot: the unit's face rows, compact);
// it waits for `expect` slices from its peers on its slot semaphore. Mask bit i (participant p0 + i) set = that peer's
// copy goes out on NoC1 (the writer), clear = NoC0 (the reader).
//
// Raw NoC (helper bypass, justification): ttnn.Mcast binds ONE sender per receiver group and equal consecutive groups;
// here every member of a group sends its slice (an all-gather) over unequal walk ranges, so each push is
// noc_async_write + one write barrier + noc_semaphore_inc per peer (as Perf 2 I6's gather_group_share.hpp). Measured
// on channel_select: per-peer unicast pushes 7474 ns vs one multicast per direction 8615 ns (the concurrent multicasts
// queue behind each other), so the multicast option was not graduated.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "aten_gather_args.hpp"

struct CsBlock {
    static constexpr uint32_t MASK_WORDS = ::aten_gather::CS_MASK_WORDS;  // groups of <= 128 participants
    static constexpr uint32_t WORDS = ::aten_gather::CS_BLOCK_WORDS;      // the scalars below, then the mask
    uint32_t p0, p1, first_slot, t0, t1, expect;
    uint32_t mask[MASK_WORDS];

    // The block whose words start at per-core arg `a` (word offsets: aten_gather_args.hpp cs_block).
    static CsBlock load(uint32_t a) {
        namespace word = ::aten_gather::cs_block;
        CsBlock b;
        b.p0 = get_arg_val<uint32_t>(a + word::P0);
        b.p1 = get_arg_val<uint32_t>(a + word::P1);
        b.first_slot = get_arg_val<uint32_t>(a + word::FIRST_SLOT);
        b.t0 = get_arg_val<uint32_t>(a + word::T0);
        b.t1 = get_arg_val<uint32_t>(a + word::T1);
        b.expect = get_arg_val<uint32_t>(a + word::EXPECT);
        for (uint32_t m = 0; m < MASK_WORDS; ++m) {
            b.mask[m] = get_arg_val<uint32_t>(a + word::MASK + m);
        }
        return b;
    }
    bool shared() const { return p1 - p0 >= 2; }
    uint32_t noc_of(uint32_t p) const {
        const uint32_t i = p - p0;
        return (mask[i >> 5] >> (i & 31)) & 1u;
    }
};

// Push this core's landed slice to the peers on NoC `which`, wait for the copies to land, then count the slice on
// each such peer's slot semaphore.
template <uint32_t tile_bytes>
FORCE_INLINE void push_slice(
    const CsBlock& b,
    uint32_t me,
    uint32_t which,
    uint32_t stage_base,
    uint32_t row_bytes,
    uint32_t stride,
    uint32_t read_bytes,
    uint32_t sem0,
    uint8_t noc_id,
    uint32_t noc_table) {  // common-arg slot of walk position 0's NoC xy
    if (b.t1 == b.t0 || read_bytes == 0) {
        return;
    }
    const uint32_t src_base = stage_base + (me == b.p0 ? b.first_slot : 0) * row_bytes;
    bool any = false;
    for (uint32_t p = b.p0; p < b.p1; ++p) {
        if (p == me || b.noc_of(p) != which) {
            continue;
        }
        const uint32_t xy = get_common_arg_val<uint32_t>(noc_table + p);
        const uint32_t dst_base = stage_base + (p == b.p0 ? b.first_slot : 0) * row_bytes;
        if (read_bytes == stride) {
            const uint32_t off = b.t0 * stride;
            noc_async_write(
                src_base + off,
                get_noc_addr(xy & 0xFFFF, xy >> 16, dst_base + off, noc_id),
                (b.t1 - b.t0) * stride,
                noc_id);
        } else {
            for (uint32_t t = b.t0; t < b.t1; ++t) {
                const uint32_t off = t * stride;
                noc_async_write(
                    src_base + off, get_noc_addr(xy & 0xFFFF, xy >> 16, dst_base + off, noc_id), read_bytes, noc_id);
            }
        }
        any = true;
    }
    if (!any) {
        return;
    }
    noc_async_write_barrier(noc_id);  // the copies landed before they are counted
    for (uint32_t p = b.p0; p < b.p1; ++p) {
        if (p == me || b.noc_of(p) != which) {
            continue;
        }
        const uint32_t xy = get_common_arg_val<uint32_t>(noc_table + p);
        const uint32_t dst_slot = p == b.p0 ? b.first_slot : 0;
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(sem0 + dst_slot), noc_id), 1, noc_id);
    }
}
