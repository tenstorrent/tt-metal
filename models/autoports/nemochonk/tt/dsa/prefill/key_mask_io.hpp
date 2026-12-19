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
#ifdef NEMO_TWIN_SCORE
        // Both readers have consumed all pilot outputs before their
        // first threshold. The original mix tile is immutable until
        // selection and rescoring finish. Each reader owns four rows.
        static_assert(QUERIES == 8 && PITCH == 8 && SAMPLE_THRESHOLD == 4);
        const auto mix = words(get_read_ptr(WEIGHTS)) + Half * 32 + r * 8;
        const auto a = mix[0], b = mix[64], c = mix[256], d = mix[320];
#endif
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
#ifdef NEMO_TWIN_SCORE
            const auto x = r * 8 + j;
            data[x] = a;
            data[64 + x] = b;
            data[256 + x] = c;
            data[320 + x] = d;
            data[128 + x] = t;
            data[192 + x] = duplicate(power(j, 0));
            data[384 + x] = duplicate(power(j, 1));
#else
            data[r * 8 + j] = t;
            data[128 + r * 8 + j] = duplicate(power(j, 0));
            data[256 + r * 8 + j] = duplicate(power(j, 1));
#endif
        }
    }
    cb_push_back(cb, 1);
}

inline uint32_t mask(uint32_t input, uint32_t row) {
    const auto p = words(input) + (PITCH + row) * 16;
    return combine(p[0], p[1]);
}

}  // namespace pf::key_filter
