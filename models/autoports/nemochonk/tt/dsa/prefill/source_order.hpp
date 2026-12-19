// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pf::source_order {
constexpr uint32_t limit = 2 * TOP + 1024;
#ifdef NEMO_TAIL_ORDER
inline auto positions(uint32_t ids) {
    // When source order fits, the end of this mover's 12,288 ID
    // words is free through the final rank and all rescore fallbacks.
    static_assert(2 * limit <= SHARDS * TOP);
    return words(ids + (SHARDS * TOP - limit) * 4);
}
#endif

// Every merge input is consumed. Scores may be destroyed, but preserve
// the picked ranks and absolute IDs until the check succeeds. Original
// scalar fallback remains exact for any source order or repeated rank.
template <bool Mapped = false>
inline bool attempt(uint32_t result, uint32_t ids, uint32_t scores, uint32_t count) {
    static_assert(SHARDS == 6 && TOP == 2048);
    if (count < TOP || count > limit) {
        return false;
    }
    const auto picked = words(result);
    const auto absolute = words(ids);
    auto marked = words(scores);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < count; ++i) {
        marked[i] = 0;
    }
    auto slot = [&](uint32_t rank) {
#ifdef NEMO_TAIL_ORDER
        if constexpr (Mapped) {
            return uint32_t(positions(ids)[rank]);
        }
#endif
        return rank;
    };
    // Publish only selected IDs. The ID + 1 convention keeps token zero.
    for (uint32_t i = 0; i < TOP; i += 4) {
        const auto a = picked[i], b = picked[i + 1], c = picked[i + 2], d = picked[i + 3];
        const auto x = absolute[a], y = absolute[b], z = absolute[c], w = absolute[d];
        marked[slot(a)] = x + 1;
        marked[slot(b)] = y + 1;
        marked[slot(c)] = z + 1;
        marked[slot(d)] = w + 1;
    }
    // Compact in place. The cursor cannot get ahead of the current
    // mark, even with repeated ranks. All valid positions are under
    // 2^31 - 1 so bit 31 of an unsigned difference detects a decrease.
    uint32_t size = 0, prev = 0, bad = 0;
    auto emit = [&](uint32_t token) {
        if (token) {
            bad |= token - prev;
            prev = token;
            marked[size++] = token - 1;
        }
    };
    uint32_t i = 0;
    for (; i + 3 < count; i += 4) {
        const auto a = marked[i], b = marked[i + 1], c = marked[i + 2], d = marked[i + 3];
        emit(a);
        emit(b);
        emit(c);
        emit(d);
    }
    for (; i < count; ++i) {
        emit(marked[i]);
    }
    if ((bad >> 31) || size != TOP) {
        return false;
    }
    noc_async_read(get_noc_addr(scores), result, TOP * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return true;
}
}  // namespace pf::source_order
