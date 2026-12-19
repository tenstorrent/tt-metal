// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "refine.hpp"

namespace pf::fused_window {
// The provisional 2048th score cannot be raised by discarding the tail's
// weaker entries. Prove that the full near interval would survive the
// local selector. Require the *entire* 8192-wide bin at its low
// edge to fit, so the selector cannot split it into later passes.
inline bool certified(uint32_t scores, uint32_t first, uint32_t n, refine::Window window, uint32_t near, uint32_t tmp) {
    constexpr uint32_t gap = 8192;
    if (!window.count || window.threshold <= gap || window.threshold > 0xffffffffu - gap) {
        return false;
    }
    const auto low = window.threshold - gap;
    const auto edge = low & ~(gap - 1);
    auto keys = words(scores);
    uint32_t count = 0;
    uint32_t i = first;
    for (; i + 3 < n; i += 4) {
        const auto a = keys[i], b = keys[i + 1], c = keys[i + 2], d = keys[i + 3];
        count += uint32_t(a >= edge) + uint32_t(b >= edge) + uint32_t(c >= edge) + uint32_t(d >= edge);
    }
    for (; i < n; ++i) {
        count += keys[i] >= edge;
    }
    if (count > TOP) {
        return false;
    }
    // A stable local selector emits whole coarse buckets above its
    // crossing first. All near entries in a single coarse bucket are
    // emitted in source order, either on this pass or the next one.
    // If the interval crosses a coarse boundary, reproduce the split
    // only if the low bucket did not fit in the first pass.
    const auto high = low >> 21;
    if ((window.threshold + gap) >> 21 == high) {
        return true;
    }
    uint32_t above = 0;
    for (uint32_t j = first; j < n; ++j) {
        above += (keys[j] >> 21) >= high;
    }
    if (above > TOP) {
        auto list = words(near), later = words(tmp);
        uint32_t head = 0, tail = 0;
        for (uint32_t j = 0; j < window.count; j++) {
            const auto idx = list[j];
            if (idx < first || (keys[idx] >> 21) > high) {
                list[head++] = idx;
            } else {
                later[tail++] = idx;
            }
        }
        for (uint32_t j = 0; j < tail; j++) {
            list[head + j] = later[j];
        }
    }
    return true;
}

template <uint32_t Half, typename Peer>
inline bool attempt(Peer peer, uint32_t scores, uint32_t result, uint32_t end, uint32_t row, bool& joined) {
    constexpr uint32_t last = SHARDS - 1, page = TOP * 4, space = SHARDS * TOP;
    static_assert(SHARDS == 6 && QUERIES == 8 && TOP == 2048 && CHUNK == 6144 && LOCAL_ROWS == 2);
    static_assert(2 * space * 4 + 8192 + 2 * space <= 131072);
    const auto tail = words(lengths(last))[row];
    if (tail <= TOP) {
        return false;
    }
    // Earlier list lengths are padded to multiples of eight. The tail
    // has its true length. Round only its DMA, never the ranking extent.
    uint32_t prefix = 0;
    for (uint32_t j = 0; j < last; ++j) {
        prefix += words(lengths(j))[row];
    }
    if (!prefix || prefix + tail > space) {
        return false;
    }
    const auto storage = get_read_ptr(SORT);
    const auto ids = scores + space * 4, hist = ids + space * 4, scratch = hist + 8192;
    const auto base = row < 4 ? storage : get_read_ptr(CUTOFF) + 131072;
    const auto src = base + row % 4 * 4 * page;
    const auto bytes = ((tail + 7) & ~7u) * 4;
    noc_async_read(peer(last, src), scores + prefix * 4, bytes);
    noc_async_read(peer(last, src + 2 * page), ids + prefix * 4, bytes);
    uint32_t dst = 0;
    for (uint32_t j = 0; j < last; ++j) {
        const auto size = words(lengths(j))[row] * 4;
        if (size) {
            const auto start = storage + row * 2 * page;
            noc_async_read(peer(j, start), scores + dst, size);
            noc_async_read(peer(j, start + page), ids + dst, size);
            dst += size;
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto n = prefix + tail;
    const auto near = get_read_ptr(Q_RM) + Half * refine::team::ROW + refine::team::NEAR;
    const auto window = refine::rank_window(scores, result, n, hist, scratch, near);
    if (!certified(scores, prefix, n, window, near, hist)) {
        return false;
    }
    const auto origin = boundary(end, last);
    auto tokens = words(ids);
    for (uint32_t i = prefix; i < n; ++i) {
        tokens[i] = tokens[i] + origin;
    }
    // A failed repair must rerank the original, locally trimmed lists.
    // They remain immutable until release_winners. Each mover joins the
    // five-processor rescore exactly once, including on replay.
    joined = true;
#ifdef SCAN_PROFILE
    const auto start = stamp();
#endif
    const auto repaired = refine::cutoff<Half>(row, scores, ids, n, result, true, window);
#ifdef SCAN_PROFILE
    words(get_read_ptr(INFO) + 1024)[6 + Half] = stamp() - start;
#endif
    return repaired;
}
}  // namespace pf::fused_window
