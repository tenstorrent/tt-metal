// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch host geometry: the ring span tables.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ttnn::operations::experimental::sparse_kv_push {

// A ring span entry by sparse_dispatch_2d's rule (mesh_routing.cpp span_entry): the fewest edges, then the shallowest,
// then of the at most two left (sorted) the one `tie` picks. Byte: forward | backward << 4.
inline uint8_t ring_span_entry(uint32_t n, uint32_t rotated_mask, uint32_t tie) {
    std::vector<uint32_t> offs;
    for (uint32_t t = 1; t < n; ++t) {
        if (rotated_mask >> t & 1) {
            offs.push_back(t);
        }
    }
    if (offs.empty()) {
        return 0;
    }
    std::vector<std::pair<uint32_t, uint32_t>> cands;
    for (uint32_t a = 0; a < n; ++a) {
        for (uint32_t b = 0; a + b < n; ++b) {
            bool covers = true;
            for (auto o : offs) {
                covers = covers && (o <= a || n - o <= b);
            }
            if (covers) {
                cands.emplace_back(a, b);
            }
        }
    }
    uint32_t m = ~0u;
    for (auto [a, b] : cands) {
        m = std::min(m, a + b);
    }
    std::vector<std::pair<uint32_t, uint32_t>> c2;
    for (auto p : cands) {
        if (p.first + p.second == m) {
            c2.push_back(p);
        }
    }
    uint32_t mm = ~0u;
    for (auto [a, b] : c2) {
        mm = std::min(mm, std::max(a, b));
    }
    std::vector<std::pair<uint32_t, uint32_t>> c3;
    for (auto p : c2) {
        if (std::max(p.first, p.second) == mm) {
            c3.push_back(p);
        }
    }
    std::sort(c3.begin(), c3.end());
    const auto [a, b] = c3[c3.size() > 1 ? tie : 0];
    return static_cast<uint8_t>(a | (b << 4));
}

// The kernels' ring table for an axis of n chips (2^n x 2 bytes), or {0} for a line.
inline std::vector<uint8_t> ring_span_table(uint32_t n, bool wrap) {
    if (!wrap) {
        return {0};
    }
    std::vector<uint8_t> t;
    for (uint32_t rm = 0; rm < (1u << n); ++rm) {
        for (uint32_t tie = 0; tie < 2; ++tie) {
            t.push_back(ring_span_entry(n, rm, tie));
        }
    }
    return t;
}

}  // namespace ttnn::operations::experimental::sparse_kv_push
