// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cutoff.hpp"

namespace pf {
// A temporary recent-key sample establishes the first global cutoff.
// Each of the six shards reads a different aligned range of 2048 keys.
// No ID from this stage is eligible for selection. We subsequently
// score the original causal list, including these pages, in order.
template <uint32_t Half, typename Fetch>
inline void pilot_bound(uint32_t id, uint32_t total, uint32_t nr, uint32_t* threshold, Fetch fetch) {
    const auto n = sample_keys(total, nr);
    if (!n) {
        return;
    }
    constexpr uint32_t cb = Half ? SECOND_LOGITS : LOGITS;
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    // The final shard always has at least 32736 keys. Reserving
    // one block from a different true shard keeps replacements
    // available if refinement displaces any of its local winners.
    const auto first = id % SHARDS == 0 ? boundary(total, SHARDS - 1) - TOP
                                        : ((total - QUERIES) & ~31u) - (SHARDS - id % SHARDS) * TOP;
    // A pair is sufficient to start either score kernel. Replenish one
    // page after consuming each result. The physical ring wraps exactly.
    auto stage = [&](uint32_t offset) {
        cb_reserve_back(IK_RM, 4);
        fetch(first + offset, get_write_ptr(IK_RM));
        noc_async_read_barrier();
        cb_push_back(IK_RM, 4);
    };
    if constexpr (Half) {
        stage(0);
        stage(32);
    }
    for (uint32_t k = 0; k < n; k += 32) {
        cb_wait_front(cb, 1);
        invalidate_l1_cache();
        auto scores = words(get_read_ptr(cb));
        for (uint32_t r = 0; r < 4; ++r) {
            auto dst = words(base + r * 32768) + k;
            // The histogram ignores order. Traverse each face in place.
            for (uint32_t f = 0; f < 2; ++f) {
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 16; ++j) {
                    dst[16 * f + j] = ordered(scores[f * 256 + (4 * Half + r) * 16 + j]);
                }
            }
        }
        cb_pop_front(cb, 1);
        if constexpr (Half) {
            if (k + 64 < n) {
                stage(k + 64);
            }
        }
    }
    uint32_t sizes[4] = {TOP, TOP, TOP, TOP};
    const auto inbox = get_read_ptr(IDS) + Half * 256;
    global_cutoff<Half, true>(id, 1, hist, base, inbox, sizes);
    for (uint32_t r = 0; r < 4; ++r) {
        const auto bound = words(inbox + 32 * r)[0];
        threshold[r] = bound > 8193 ? bound - 8193 : 0;
    }
}
}  // namespace pf
