// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in pf by cutoff.hpp. Two independent halfword counters per
// bucket occupy the upper half of a zeroed 8 KiB row. The lower half
// is the final dense histogram read by all six peers.
inline void clear_cutoff_rows(uint32_t hist) {
    static_assert(32768 % MEM_ZEROS_SIZE == 0);
    for (uint32_t j = 0; j < 32768; j += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), hist + j, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
}

inline void lane_histogram(uint32_t row, uint32_t input, uint32_t n) {
    const auto keys = words(input);
    const auto even = narrow_counts(row + FINE_BYTES);
    const auto odd = even + 1024;
    constexpr uint32_t start = 3872;
    constexpr uint32_t sign = 8192;
    uint32_t outside = 0;
    auto index = [&](uint32_t key) {
        const uint32_t code = (key >> 18) - start;
        outside |= code;
        // Mask before use, including scores outside both fast ranges.
        return (code & 511u) | ((code >> 4) & 512u);
    };
    uint32_t j = 0;
    for (; j + 3 < n; j += 4) {
        const auto ka = keys[j], kb = keys[j + 1], kc = keys[j + 2], kd = keys[j + 3];
        const auto a = index(ka), b = index(kb);
        const auto va = even[a], vb = odd[b];
        const auto c = index(kc), d = index(kd);
        // Each pair can collide with the next pair in either lane.
        even[a] = va + 1;
        odd[b] = vb + 1;
        const auto vc = even[c], vd = odd[d];
        even[c] = vc + 1;
        odd[d] = vd + 1;
    }
    for (; j < n; ++j) {
        const auto k = index(keys[j]);
        even[k] = even[k] + 1;
    }
    if (outside & ~(511u | sign)) {
        // Restore all fine and summary counts with the full signed,
        // saturating calculation. No consumer has seen a partial result.
        packed_histogram(row, input, n);
        return;
    }

    // 3872..4383 and 12064..12575 map to groups 6..13 and 19..26.
    // Counts total <=4096, so adjacent halfwords cannot carry.
    auto summary = words(row + FINE_BYTES);
    for (uint32_t group = 0; group < 16; ++group) {
        const auto dest = group + (group < 8 ? 6 : 11);
        const auto source = summary + 32 * group;
        auto target = words(row + SUMMARY_BYTES * dest);
        uint32_t a = 0, b = 0;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 32; i += 2) {
            const auto x = source[i], y = source[i + 1];
            const auto u = x + source[i + 512], v = y + source[i + 513];
            target[i] = u;
            target[i + 1] = v;
            a += u;
            b += v;
        }
        // The first 32 words also hold input group zero. Wait until
        // both lanes have been consumed before writing any summary.
        if (group == 0) {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 32; ++i) {
                summary[i] = 0;
            }
        }
        const auto sum = a + b;
        summary[dest] = (sum & 65535) + (sum >> 16);
    }
}
