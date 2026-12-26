// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail: the scalar top-k of one token's router logits.
//
// Order: descending value, equal values by ascending expert index (torch's stable descending sort). -0.0 equals +0.0;
// NaN of either sign ranks above +inf, as in torch.topk. Plain C++ without device headers: the reader kernel and
// tests/test_router_tail_select_no_device.py both build it.

#pragma once

#include <cstdint>

namespace router_select {

// An unsigned key whose order is the float order of `bits` (fp32 bit pattern) under the rules above.
constexpr uint32_t order_key(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return 0xFFFFFFFFu;  // NaN
    }
    if (bits == 0x80000000u) {
        bits = 0;  // -0.0
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The element offset of (row, col) in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t face_offset(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// The number of set bits of `mask`.
constexpr uint32_t token_count(uint32_t mask) {
    uint32_t count = 0;
    for (; mask != 0; mask &= mask - 1) {
        ++count;
    }
    return count;
}

// The `k` largest of `n` (>= k) candidates, in order, into bits / index. load(i) returns candidate i's fp32 bits and
// expert(i) its expert. Equal values keep the earlier candidate ahead, so candidates must come in ascending expert
// order among equal values: experts in order, or per-range top-k lists (each in this order) by ascending range.
template <uint32_t k, typename Load, typename Expert>
inline void top_k(Load load, Expert expert, uint32_t n, uint32_t* bits, uint16_t* index) {
    uint32_t keys[k];
    uint32_t filled = 0;
    for (uint32_t e = 0; e < n; ++e) {
        const uint32_t value = load(e);
        const uint32_t key = order_key(value);
        if (filled == k && key <= keys[k - 1]) {
            continue;  // an equal key keeps the lower expert ahead
        }
        uint32_t slot = filled < k ? filled++ : k - 1;
        while (slot > 0 && keys[slot - 1] < key) {
            keys[slot] = keys[slot - 1];
            bits[slot] = bits[slot - 1];
            index[slot] = index[slot - 1];
            --slot;
        }
        keys[slot] = key;
        bits[slot] = value;
        index[slot] = static_cast<uint16_t>(expert(e));
    }
}

}  // namespace router_select
