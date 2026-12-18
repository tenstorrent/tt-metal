// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "key_masks.hpp"

namespace pf::key_filter {

// Two aliases on the same BF16 queue. Each data mover populates only
// its own four rows, then TRISC waits for both before copying the tile.
template <uint32_t Half>
inline void send(uint32_t total, uint32_t nr, uint32_t processed, const uint32_t* threshold) {
    if (!publish(total, nr, processed)) {
        return;
    }
    constexpr auto cb = Half ? SECOND : FIRST;
    cb_reserve_back(cb, 1);
    auto data = words(get_write_ptr(cb)) + Half * 32;
    for (uint32_t r = 0; r < 4; ++r) {
        const auto t = duplicate(lower(threshold[r]));
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            data[r * 8 + j] = t;
            data[128 + r * 8 + j] = duplicate(power(j, 0));
            data[256 + r * 8 + j] = duplicate(power(j, 1));
        }
    }
    cb_push_back(cb, 1);
}

inline uint32_t mask(uint32_t input, uint32_t row) {
    const auto p = words(input) + (PITCH + row) * 16;
    return combine(p[0], p[1]);
}

}  // namespace pf::key_filter
