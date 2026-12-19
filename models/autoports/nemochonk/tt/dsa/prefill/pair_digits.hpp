// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included inside pf. The final ranks are indices into the original
// candidate IDs. Both digit counts are invariant under the low pass.
namespace pair_digits {
template <bool High>
inline void scatter(uint32_t src, uint32_t dst, uint32_t hist, uint32_t bins) {
    const auto counts = words(hist);
    uint32_t start = 0;
    for (uint32_t j = 0; j < bins; ++j) {
        const auto size = counts[j];
        counts[j] = start;
        start += size;
    }
    const auto input = words(src);
    const auto out = words(dst);
    for (uint32_t i = 0; i < TOP; ++i) {
        const auto id = input[i];
        const auto digit = High ? id >> 10 : id & 1023u;
        const auto index = counts[digit];
        counts[digit] = index + 1;
        out[index] = id;
    }
}

inline void order(uint32_t result, uint32_t ids, uint32_t temp, uint32_t hist, uint32_t last) {
    const auto ranks = words(result);
    const auto absolute = words(ids);
    const auto low = words(hist);
    const auto high = words(hist + 4096);
    const auto bins = 1 + (last >> 10);
    clear(hist, 1024 + bins);
    // Count both digits for each pair of winners before either scatter.
    // Keep updates sequential since both IDs can hit either bucket.
    static_assert(TOP % 2 == 0);
    auto record = [&](uint32_t j, uint32_t id) {
        const auto l = id & 1023u;
        const auto h = id >> 10;
        const auto nl = low[l];
        const auto nh = high[h];
        ranks[j] = id;
        low[l] = nl + 1;
        high[h] = nh + 1;
    };
    for (uint32_t j = 0; j < TOP; j += 2) {
        const auto a = ranks[j];
        const auto b = ranks[j + 1];
        const auto x = absolute[a];
        const auto y = absolute[b];
        record(j, x);
        record(j + 1, y);
    }
    scatter<false>(result, temp, hist, 1024);
    scatter<true>(temp, result, hist + 4096, bins);
}
}  // namespace pair_digits
