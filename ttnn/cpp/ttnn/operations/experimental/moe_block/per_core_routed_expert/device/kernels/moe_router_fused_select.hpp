// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The fused router's top-k selection (writer_moe_router_fused.cpp, and with split selection also
// reader_moe_router_scores.cpp for rows 0-15): from a unit's scores and biased scores (expert tiles of 32 x 32 fp32
// words in L1) each row's top_k experts by biased score (ties: the lower expert), their unbiased scores to the
// selected tiles (choice j of row i: tile j, row i, column 0) and the ids (head * experts + e, 16 words a row).
namespace moe_fused_select {

constexpr uint32_t TILE_WORDS = 1024;
constexpr uint32_t IDS_ROW_WORDS = 16;

// fp32 bits -> a key whose unsigned order is the float order
FORCE_INLINE uint32_t order_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// word offset of (row, column) within a 32 x 32 tile of 32-bit words (faces of 16 x 16)
FORCE_INLINE uint32_t at32(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// Row `row`'s top_k experts (ids in descending order of biased score, ties: the lower expert first). Experts are
// scanned in increasing order and a later expert only displaces an earlier one with a strictly larger key.
// The scan's common case is one load and one compare: while the k-th key is a non-negative float, a value passes
// only if its bits, as a signed integer, exceed the k-th value's (negative floats are negative integers; the same
// order as the keys, -0 below +0 included); otherwise (a negative k-th value, rare) the keys are compared.
template <uint32_t ET, uint32_t top_k>
FORCE_INLINE void select_row(const uint32_t* biased, uint32_t row, uint32_t* id) {
    uint32_t key[top_k];
    uint32_t n = 0, threshold = 0;
    int32_t bound = 0;  // the k-th value's bits, while it is non-negative
    bool fast = false;  // the k-th value is non-negative
    const uint32_t face_row = (row >> 4) * 512 + (row & 15) * 16;
    const auto insert = [&](uint32_t bits, uint32_t e) {
        const uint32_t k = order_key(bits);
        uint32_t p = n < top_k ? n++ : top_k - 1;
        while (p > 0 && key[p - 1] < k) {
            key[p] = key[p - 1];
            id[p] = id[p - 1];
            --p;
        }
        key[p] = k;
        id[p] = e;
        threshold = key[top_k - 1];
        fast = n == top_k && threshold >= 0x80000000u;
        bound = static_cast<int32_t>(threshold & 0x7FFFFFFFu);
    };
    for (uint32_t s = 0; s < 2 * ET; ++s) {  // 16 experts at a time, in expert order
        const uint32_t* v = biased + (s >> 1) * TILE_WORDS + face_row + (s & 1) * 256;
        const uint32_t e0 = s * 16;
        // the 16 values first: independent L1 loads overlap (each takes 8+ cycles on the in-order core), where a
        // load feeding the next compare would stall on each
        uint32_t vals[16];
#pragma GCC unroll 16
        for (uint32_t c = 0; c < 16; ++c) {
            vals[c] = v[c];
        }
#pragma GCC unroll 16
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t b = vals[c];
            if (fast) {
                if (static_cast<int32_t>(b) <= bound) {
                    continue;
                }
            } else if (n == top_k && order_key(b) <= threshold) {
                continue;
            }
            insert(b, e0 + c);
        }
    }
}

// Rows [r0, r1) of a unit (rows from `valid` on: tile padding, selected score 0, ids not written).
template <uint32_t ET, uint32_t top_k>
FORCE_INLINE void select_rows(
    const uint32_t* scores,
    const uint32_t* biased,
    uint32_t r0,
    uint32_t r1,
    uint32_t valid,
    uint32_t id_base,
    volatile tt_l1_ptr uint32_t* selected,
    volatile tt_l1_ptr uint32_t* ids) {
    for (uint32_t i = r0; i < r1; ++i) {
        if (i >= valid) {
            for (uint32_t j = 0; j < top_k; ++j) {
                selected[j * TILE_WORDS + at32(i, 0)] = 0;
            }
            continue;
        }
        uint32_t id[top_k];
        select_row<ET, top_k>(biased, i, id);
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t e = id[j];
            ids[i * IDS_ROW_WORDS + j] = id_base + e;
            selected[j * TILE_WORDS + at32(i, 0)] = scores[(e >> 5) * TILE_WORDS + at32(i, e & 31)];
        }
    }
}

}  // namespace moe_fused_select
