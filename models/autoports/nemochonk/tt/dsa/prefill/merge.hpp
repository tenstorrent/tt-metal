// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"
#ifdef REFINE_INDEX
#include "refine.hpp"
#endif

namespace pf {
// The score lists stay live through release_winners or the fabric
// exchange. In parallel mode each processor has its own 128 KiB scratch.
template <uint32_t Half = 0>
inline void merge_rows(uint32_t id, uint32_t first, uint32_t nr, uint32_t local) {
    constexpr uint32_t page = TOP * 4;
    const auto start = id - id % SHARDS;
    const auto end = first + nr;
    const auto storage = get_read_ptr(SORT);
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + start + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    const auto scores = get_read_ptr(CUTOFF) + Half * 131072;
    const auto ids = scores + page * SHARDS;
    const auto hist = ids + page * SHARDS;
    const auto scratch = hist + 8192;
#ifdef SPLIT_MERGE
    static_assert(LOCAL_ROWS == 2 && (SHARDS == 4 || SHARDS == 6) && ALL_HEADS);
    static_assert(2 * SHARDS * page + 8192 + SHARDS * TOP * 2 <= 131072);
    using Offset = uint16_t;
    constexpr uint32_t limit = Half + 1;
#else
    static_assert((3 * SHARDS + 2) * page + 8192 <= 64 * 4096);
#ifdef REFINE_INDEX
    using Offset = uint32_t;
#endif
    constexpr uint32_t limit = LOCAL_ROWS;
#endif
    for (uint32_t i = Half; i < limit; ++i) {
        const auto r = (id % SHARDS) * LOCAL_ROWS + i;
        if (r >= nr || first + r < TOP) {
            continue;
        }
        uint32_t count = 0;
        for (uint32_t j = 0; j < SHARDS; ++j) {
            const auto lo = boundary(end, j);
            const auto hi = boundary(end, j + 1);
            auto rows = length((hi > first + r + 1 ? first + r + 1 : hi) - lo);
#ifdef TRIM_MERGE
            const auto available = words(lengths(j))[r];
            rows = rows < available ? rows : available;
            if (!rows) {
                continue;
            }
#endif
            const auto src = peer(j, storage + 2 * page * r);
            noc_async_read(src, scores + 4 * count, rows * 4);
            noc_async_read(src + page, ids + 4 * count, rows * 4);
            count += rows;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        clear(hist);
        for (uint32_t k = 0; k < count; ++k) {
            add(hist, words(scores)[k]);
        }
#ifdef SPLIT_MERGE
        bool ready = false;
#endif
#ifdef REFINE_INDEX
        if (first + r >= 262144) {
            // Keep the lists intact while locating the provisional cutoff.
            select<true, false, Offset>(scores, local + page * i, scratch, count, 0, hist, true);
#ifdef SCAN_PROFILE
            const auto refine_start = stamp();
#endif
            const bool repaired = refine::cutoff(r, scores, ids, count, local + page * i);
#ifdef SCAN_PROFILE
            words(get_read_ptr(INFO) + 1024)[6 + Half] = stamp() - refine_start;
#endif
#ifdef SPLIT_MERGE
            ready = repaired;
#endif
            if (!repaired) {
                clear(hist);
                for (uint32_t k = 0; k < count; ++k) {
                    add(hist, words(scores)[k]);
                }
            }
        }
#endif
#ifdef SPLIT_MERGE
        const auto result = local + page * i;
        if (!ready) {
            select<true, false, Offset>(scores, result, scratch, count, 0, hist, true);
        }
        for (uint32_t k = 0; k < TOP; ++k) {
            words(result)[k] = words(ids)[words(result)[k]];
        }
#ifdef ORDERED_BITS
        // Both data movers own 128 KiB each until they release the IDs.
        sort_row(result, scores, first + r);
#endif
#else
        select(scores, local + page * i, scratch, count, 0, hist, true, ids);
#endif
    }
}

}  // namespace pf
