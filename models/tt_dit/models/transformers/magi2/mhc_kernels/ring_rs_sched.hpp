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

template <uint32_t S, uint32_t RC, uint32_t TS, uint32_t HL>
FORCE_INLINE Item item(uint32_t r, uint32_t i) {
    Item it;
    it.k = i / (2 * RC);
    it.p = i % (2 * RC);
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
