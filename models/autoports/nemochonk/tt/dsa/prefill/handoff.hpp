// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"
#ifdef NEMO_TAIL_ORDER
#include "source_order.hpp"
#endif

namespace pf {
// The last context shard owns no output rows. Its unmodified candidates
// remain live in SORT and the upper half of CUTOFF until release_winners.
// The four reducing workers each handle one row on each data mover.
template <typename Peer>
inline uint32_t select_tail(Peer peer, uint32_t scores, uint32_t ids, uint32_t end, uint32_t row) {
    constexpr uint32_t last = SHARDS - 1, capacity = 4096, bytes = 4 * capacity;
    static_assert(SHARDS == 6 && QUERIES == 8 && LOCAL_ROWS == 2 && ALL_HEADS);
    static_assert(CHUNK + TOP == 2 * capacity && capacity <= 65536);
    // The preceding shards have at least TOP causal keys each. Their
    // advertised lengths already include alignment to eight entries.
    uint32_t prefix = 0;
    for (uint32_t j = 0; j < last; ++j) {
        prefix += words(lengths(j))[row];
    }
    const auto n = words(lengths(last))[row];
    if (!n) {
        return 0;
    }
    const auto count = (n + 7) & ~7u;
    const auto base = row < 4 ? get_read_ptr(SORT) : get_read_ptr(CUTOFF) + 131072;
    const auto source = base + (row % 4) * 2 * bytes;
    const auto origin = boundary(end, last);
    const auto result = scores + prefix * 4;
    const auto out = ids + prefix * 4;
    // Merge keys and IDs use 96 KiB. The last 32 KiB can receive the
    // full candidate list in two aligned reads, then become scratch.
    constexpr uint32_t buffer = 2 * SHARDS * TOP * 4;
    static_assert(buffer + 2 * bytes <= 131072);
    const auto keys = n <= TOP ? result : scores + buffer;
    const auto offsets = n <= TOP ? out : scores + buffer + bytes;
    noc_async_read(peer(last, source), keys, count * 4);
    noc_async_read(peer(last, source + bytes), offsets, count * 4);
#ifdef NEMO_TAIL_ORDER
    // select() can reorder the tail. Retain its input positions in
    // unused ID storage, leaving both score order and tie handling
    // unchanged through global ranking and refinement.
    const bool map = n > TOP && prefix + n <= source_order::limit;
    const auto slots = source_order::positions(ids);
    if (map) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < prefix; ++i) {
            slots[i] = i;
        }
    }
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (n <= TOP) {
        for (uint32_t i = 0; i < n; ++i) {
            words(out)[i] = words(out)[i] + origin;
        }
        for (uint32_t i = n; i < count; ++i) {
            words(result)[i] = 0;
            words(out)[i] = origin;
        }
        return count;
    }
    // Before fetching any earlier list, the first 16 KiB of scores
    // hold an 8 KiB histogram and up to 4096 uint16_t indices. The
    // selector emits the same stable ranks as on the source worker.
    static_assert(8192 + 2 * capacity <= SHARDS * TOP * 4);
    clear(scores);
    for (uint32_t i = 0; i < n; ++i) {
        add(scores, words(keys)[i]);
    }
    select<true, false, uint16_t>(keys, out, scores + 8192, n, 0, scores, true);
    for (uint32_t i = 0; i < TOP; ++i) {
        const auto idx = words(out)[i];
#ifdef NEMO_TAIL_ORDER
        if (map) {
            slots[prefix + i] = prefix + idx;
        }
#endif
        words(result)[i] = words(keys)[idx];
        words(out)[i] = origin + words(offsets)[idx];
    }
    return TOP;
}
}  // namespace pf
