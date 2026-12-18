// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace lane_plan {
constexpr uint32_t capacity = 1776, lanes = 3, stride = 34;
constexpr uint32_t words = ((capacity / lanes + 1) * stride + 31) / 32 * 32;
static_assert(words * 2 == 40384);
constexpr uint32_t offset(uint32_t group) { return group % lanes * words + (1 + group / lanes) * stride; }

// Walk lanes 0,1,2 in order, advancing by one record on wrap.
// The final record on a lane starts strictly below the next header.
struct Cursor {
    static_assert(lanes == 3 && capacity / lanes * stride < words);
    uint32_t next = stride;
    inline uint32_t take() {
        const uint32_t prev = next;
        next += words;
        if (next >= lanes * words) {
            next -= lanes * words - stride;
        }
        return prev;
    }
};

// The same global group count and per-panel watermarks precede each
// local list. Release begins only once all copies are visible.
template <typename Records>
inline void replicate_header(Records records) {
    for (uint32_t j = 0; j < 33; ++j) {
        const auto v = records[j];
        records[words + j] = v;
        records[2 * words + j] = v;
    }
}
}  // namespace lane_plan
