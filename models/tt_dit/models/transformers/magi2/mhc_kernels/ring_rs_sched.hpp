// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter as one ring program (ring_rs.py): the schedule every kernel walks (a48's
// ring_combine_sched.hpp). Shard s (R rows of every head) has TS token tiles per head, cut into 2 RC parts. Parts
// 0 .. RC - 1 travel forward (+1), parts RC .. 2 RC - 1 backward. Step k (0 .. S - 1) of ring position r handles, for
// a forward part, shard r - 1 - k, for a backward part, shard r + 1 + k: at step 0 the part's partial sum starts, at
// steps 1 .. S - 1 the previous device's sum is added, and step S - 1 is the device's own shard (the final sum). Items
// in order: k, then part p. Item tiles: for each head h, the part's token tiles t of shard s; m = h * len + (t - t0);
// a core takes m in [c * M / NC, (c + 1) * M / NC).

#pragma once

#include <cstdint>

namespace ring_rs {

struct Item {
    uint32_t s, p, k, t0, len, m;
};

#ifndef RC_MRING
#define RC_MRING 0
#endif
// a70 s24 (moe_ring join): from step RC_JOIN_K on, an item's tiles are dealt over the RC_NC combine cores (indices
// 0 .. RC_NC - 1) and the RC_NJ expert cores (RC_NC + expert core id), which take their share once their experts are done
#ifndef RC_JOIN_K
#define RC_JOIN_K 0
#endif
#ifndef RC_NJ
#define RC_NJ 0
#endif
#define RC_ITEM_NC(k) ((RC_JOIN_K && (k) >= RC_JOIN_K) ? RC_NC + RC_NJ : RC_NC)

template <uint32_t S, uint32_t RC, uint32_t TS, uint32_t HL>
FORCE_INLINE Item item(uint32_t r, uint32_t i) {
    Item it;
    it.k = i / (2 * RC);
    it.p = i % (2 * RC);
#if RC_MRING
    // a70 s23 MoE ring (moe_ring.py): hop k of ring position r holds the forward half (token tiles 0 .. TSF - 1 of
    // every head) of shard r - k and the backward half (TSF .. TS - 1) of shard r + k; each half cut into RC parts.
    // At hop 0 the accumulator starts (own shard), at hops 1 .. S - 1 the previous device's sum is added; after hop
    // S - 1 the sum goes to its owner (the next device in its direction).
    {
        constexpr uint32_t TSF = (TS + 1) / 2, TSB = TS - TSF;
        const bool fwd = it.p < RC;
        const uint32_t pp = fwd ? it.p : it.p - RC;
#if defined(RC_MLAST) && RC_MLAST
        // a70 s24 (RC_MLAST): the accumulator of shard s starts at s + 1 (forward) and ends at its owner s, so step k
        // holds shard r - 1 - k (the experts' hop k + 1; the own shard, hop 0, last) and the final sum stays local
        it.s = fwd ? (r + 2 * S - 1 - it.k) % S : (r + 1 + it.k) % S;
#else
        it.s = fwd ? (r + S - it.k) % S : (r + it.k) % S;
#endif
        if (fwd) {
            it.t0 = pp * TSF / RC;
            it.len = (pp + 1) * TSF / RC - it.t0;
        } else {
            it.t0 = TSF + pp * TSB / RC;
            it.len = TSF + (pp + 1) * TSB / RC - it.t0;
        }
        it.m = HL * it.len;
        return it;
    }
#endif
    it.s = it.p < RC ? (r + 2 * S - 1 - it.k) % S : (r + 1 + it.k) % S;
    it.t0 = it.p * TS / (2 * RC);
    it.len = (it.p + 1) * TS / (2 * RC) - it.t0;
    it.m = HL * it.len;
    return it;
}

FORCE_INLINE void core_range(uint32_t m, uint32_t c, uint32_t nc, uint32_t* m0, uint32_t* m1) {
    *m0 = (uint32_t)(((uint64_t)m * c) / nc);
    *m1 = (uint32_t)(((uint64_t)m * (c + 1)) / nc);
}

// token tile (in the [HL * T] token tiles of all rows) and local tile (in the [HL * TS] of this shard) of item tile m
template <uint32_t T, uint32_t TS>
FORCE_INLINE uint32_t token_tile(const Item& it, uint32_t m) {
    const uint32_t h = m / it.len, t = it.t0 + (m - h * it.len);
    return h * T + it.s * TS + t;
}
template <uint32_t TS>
FORCE_INLINE uint32_t local_tile(const Item& it, uint32_t m) {
    const uint32_t h = m / it.len, t = it.t0 + (m - h * it.len);
    return h * TS + t;
}

}  // namespace ring_rs
