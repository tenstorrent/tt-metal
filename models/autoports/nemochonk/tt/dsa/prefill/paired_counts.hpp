// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace paired_counts {
// At most 4096 keys, so both halfword counters fit even on a full tie.
// Each pair has disjoint destinations. Keep both loads ahead of the stores.
template <typename Keys, typename Counts>
inline void build(Keys keys, Counts half, uint32_t n) {
    uint32_t i = 0;
#if PAIRED_COUNTS == 2
#pragma GCC unroll 4
#endif
    for (; i + 1 < n; i += 2) {
        const auto a = keys[i];
        const auto b = keys[i + 1];
        const auto x = (a >> 21) * 2;
        const auto y = (b >> 21) * 2 + 1;
        const auto u = half[x];
        const auto v = half[y];
        half[x] = u + 1;
        half[y] = v + 1;
    }
    if (i < n) {
        const auto x = (keys[i] >> 21) * 2;
        half[x] = half[x] + 1;
    }
}

inline uint32_t sum(uint32_t packed) { return (packed & 65535u) + (packed >> 16); }
}  // namespace paired_counts
