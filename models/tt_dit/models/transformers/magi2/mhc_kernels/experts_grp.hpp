// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a40 GRP (expert_kernel.py CFG "grp"): the cores that run pieces of one expert at the same time (an expert split by
// the deal over consecutive cores; up to EX_GRP of them per group) read its weights from DRAM once per group: per
// weight block, each of the k members reads 1/k of the block and writes it into the same CB slot of the other members
// (all-gather over the NoC, as a39's DUO for pairs). Same data in the same CB pages as reading the whole block:
// bit-identical results.
//
// Plan page (written by the reader, after the units and the reader's two stamp words): per unit u at
// GRP_BASE + u * GRP_W: k, my rank, then k members (deal core | semaphore set << 16). A core takes part in at most two
// groups: the one of its first deal piece (semaphore set 0) and of its last piece (set 1), so each set serves at most
// one unit per launch and its counters count that unit's blocks from 0. The CB slot of block j is the same on all
// cores (every unit pushes EX_J blocks, a multiple of the ring's slots, so each unit starts at slot 0).
//
// Ordering: a member signals "free" for block j after reserving its slot, then reads its slice; a sender waits until
// all k - 1 others signalled block j (the counts are cumulative; no member can signal block j + 1 before every member
// signalled block j, since that needs everyone's data for block j), writes its slice to each, then "arrived".

#pragma once

#include <cstdint>

#ifndef EX_GRP
#define EX_GRP 0
#endif

namespace experts_grp {

constexpr uint32_t kW = 2 + (EX_GRP > 0 ? EX_GRP : 1);  // words per unit in the group region
constexpr uint32_t kBase = 1 + 4 * EX_PLAN_CAP + 2;      // plan words: count, units, reader stamps, then groups
constexpr uint32_t kAll = kBase + kW * EX_PLAN_CAP;        // then the deal's pieces (scratch)

FORCE_INLINE void move_unit(volatile tt_l1_ptr uint32_t* plan, uint32_t from, uint32_t to) {  // from > to
    volatile tt_l1_ptr uint32_t* gi = plan + kBase;
    uint32_t uw[4], gw[kW];
    for (uint32_t i = 0; i < 4; ++i) uw[i] = plan[1 + from * 4 + i];
    for (uint32_t i = 0; i < kW; ++i) gw[i] = gi[from * kW + i];
    for (uint32_t u = from; u > to; --u) {
        for (uint32_t i = 0; i < 4; ++i) plan[1 + u * 4 + i] = plan[1 + (u - 1) * 4 + i];
        for (uint32_t i = 0; i < kW; ++i) gi[u * kW + i] = gi[(u - 1) * kW + i];
    }
    for (uint32_t i = 0; i < 4; ++i) plan[1 + to * 4 + i] = uw[i];
    for (uint32_t i = 0; i < kW; ++i) gi[to * kW + i] = gw[i];
}

// the group of each of this core's units from the deal's pieces (all, in deal order: an expert's pieces are
// consecutive), then the shared units first (set 0, then set 1): a group waits for its slowest member, so no member
// runs its unshared units before its shared ones
FORCE_INLINE void setup(
    volatile tt_l1_ptr uint32_t* plan, uint32_t units, volatile tt_l1_ptr uint32_t* all, uint32_t nall, uint32_t me) {
    volatile tt_l1_ptr uint32_t* gi = plan + kBase;
    int32_t first_shared[2] = {-1, -1};
    (void)move_unit;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t g = plan[1 + u * 4];
        volatile tt_l1_ptr uint32_t* info = gi + u * kW;
        info[0] = 1;
        info[1] = 0;
        uint32_t i0 = 0;
        while (i0 < nall && (all[i0] & 0xFF) != g) ++i0;
        // a40 (time4): sharing among every piece chained the cores (a core in two groups waits for both: the start
        // and end cores of hot experts linked all groups, 8 ms at Zipf 0). Only pieces that are their core's only
        // piece share (members of no other group); the edge pieces read on their own.
        const auto only = [&](uint32_t i) {
            const uint32_t core = (all[i] >> 8) & 0xFF;
            return ((all[i] >> 16) & 1) && !((all[i] >> 17) & 1) && (i + 1 >= nall || ((all[i + 1] >> 8) & 0xFF) != core);
        };
        uint32_t i1 = i0, mine = 0xFFFFFFFFu, n_only = 0;
        while (i1 < nall && (all[i1] & 0xFF) == g) {
            if (only(i1)) {
                if (((all[i1] >> 8) & 0xFF) == me) mine = n_only;
                ++n_only;
            }
            ++i1;
        }
        if (mine == 0xFFFFFFFFu || n_only < 2) continue;
        constexpr uint32_t G = EX_GRP > 0 ? EX_GRP : 1;
        // n_only members in chunks of up to G, sizes balanced (ceil(n / G) chunks)
        const uint32_t chunks = (n_only + G - 1) / G;
        const uint32_t ch = mine * chunks / n_only;
        const uint32_t c0 = (ch * n_only + chunks - 1) / chunks, c1 = ((ch + 1) * n_only + chunks - 1) / chunks;
        if (c1 - c0 < 2) continue;
        info[0] = c1 - c0;
        info[1] = mine - c0;
        uint32_t m = 0;
        for (uint32_t i = i0; i < i1; ++i) {
            if (only(i)) {
                if (m >= c0 && m < c1) info[2 + m - c0] = (all[i] >> 8) & 0xFF;  // set 0
                ++m;
            }
        }
    }
    (void)first_shared;  // a shared unit is its core's only unit: no reordering
}

// one weight block of tiles [page0, page0 + tiles) into cb, shared with the unit's group (info: plan words of the
// unit). xy(core) -> packed NoC x | y << 16 of a deal core. sem_base: semaphore ids sem_base + 2 s (free), + 1
// (arrived) for set s. j: block index within the unit.
template <typename Acc, typename XY>
FORCE_INLINE void block(
    Noc& noc,
    const Acc& acc,
    CircularBuffer& cb,
    uint32_t tiles,
    uint32_t tile_bytes,
    uint32_t page0,
    volatile tt_l1_ptr uint32_t* info,
    const XY& xy,
    uint32_t sem_base,
    uint32_t j) {
    const uint32_t k = info[0], rank = info[1];
    cb.reserve_back(tiles);
    if (k <= 1) {
        for (uint32_t i = 0; i < tiles; ++i) {
            noc.async_read(acc, cb, tile_bytes, {.page_id = page0 + i}, {.offset_bytes = i * tile_bytes});
        }
        noc.async_read_barrier();
        cb.push_back(tiles);
        return;
    }
    const uint32_t slot = cb.get_write_ptr();
    const uint32_t my_set = info[2 + rank] >> 16;
    for (uint32_t m = 0; m < k; ++m) {
        if (m != rank) {
            const uint32_t w = info[2 + m], c = xy(w & 0xFFFF);
            noc_semaphore_inc(get_noc_addr(c & 0xFFFF, c >> 16, get_semaphore(sem_base + 2 * (w >> 16))), 1);
        }
    }
    const uint32_t lo = rank * tiles / k, hi = (rank + 1) * tiles / k;
    for (uint32_t i = lo; i < hi; ++i) {
        noc.async_read(acc, cb, tile_bytes, {.page_id = page0 + i}, {.offset_bytes = i * tile_bytes});
    }
    noc.async_read_barrier();
    const uint32_t need = (j + 1) * (k - 1);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base + 2 * my_set)), need);
    const uint32_t src = slot + lo * tile_bytes;
    for (uint32_t m = 0; m < k; ++m) {
        if (m != rank && hi > lo) {
            const uint32_t c = xy(info[2 + m] & 0xFFFF);
            noc_async_write(src, get_noc_addr(c & 0xFFFF, c >> 16, src), (hi - lo) * tile_bytes);
        }
    }
    noc_async_write_barrier();
    for (uint32_t m = 0; m < k; ++m) {
        if (m != rank) {
            const uint32_t w = info[2 + m], c = xy(w & 0xFFFF);
            noc_semaphore_inc(get_noc_addr(c & 0xFFFF, c >> 16, get_semaphore(sem_base + 2 * (w >> 16) + 1)), 1);
        }
    }
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base + 2 * my_set + 1)), need);
    cb.push_back(tiles);
}

}  // namespace experts_grp
