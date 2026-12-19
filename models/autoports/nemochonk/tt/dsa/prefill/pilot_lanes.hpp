// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pf::pilot_lanes {
// Each mover owns four rows, each with independent even and odd
// halfword counters. Gather eight old counts before the first write.
// Hits in different rows or parities cannot alias, even on a tie.
template <uint32_t Half, typename Words>
inline void count(uint32_t hist, Words scores) {
    static_assert(QUERIES == 8 && SAMPLE_THRESHOLD == 4 && FINE_BYTES == 4096);
    for (uint32_t face = 0; face < 2; ++face) {
        const auto src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scores + face * 256 + Half * 64);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 32; j += 4) {
            const auto a = src[j], b = src[j + 2], c = src[j + 32], d = src[j + 34];
            const auto e = src[j + 64], f = src[j + 66], g = src[j + 96], h = src[j + 98];
            auto p0 = narrow_counts(hist + 0) + a, p1 = narrow_counts(hist + 4096) + b;
            auto p2 = narrow_counts(hist + 8192) + c, p3 = narrow_counts(hist + 12288) + d;
            auto p4 = narrow_counts(hist + 16384) + e, p5 = narrow_counts(hist + 20480) + f;
            auto p6 = narrow_counts(hist + 24576) + g, p7 = narrow_counts(hist + 28672) + h;
            const auto v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
            const auto v4 = *p4, v5 = *p5, v6 = *p6, v7 = *p7;
            *p0 = v0 + 1;
            *p1 = v1 + 1;
            *p2 = v2 + 1;
            *p3 = v3 + 1;
            *p4 = v4 + 1;
            *p5 = v5 + 1;
            *p6 = v6 + 1;
            *p7 = v7 + 1;
        }
    }
}
}  // namespace pf::pilot_lanes
