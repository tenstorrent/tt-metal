// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace sample {

// Map IEEE binary32 words into unsigned integer order. Treat both zeroes identically.
inline uint32_t key(uint32_t x) {
    x = (x & 0x7fffffffU) ? x : 0;
    return (x >> 31) ? ~x : x ^ 0x80000000U;
}

inline float unkey(uint32_t k) { return __builtin_bit_cast(float, (k >> 31) ? k ^ 0x80000000U : ~k); }

// Philox2x32-10. All 64 seed bits participate without conversion through FP32.
inline uint32_t random_word(uint32_t id, uint32_t position, uint32_t seed_lo, uint32_t seed_hi) {
    uint32_t x = id, y = position ^ seed_hi, k = seed_lo + seed_hi * 0x85ebca6bU;
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t p = static_cast<uint64_t>(x) * 0xd256d193U;
        x = static_cast<uint32_t>(p >> 32) ^ y ^ k;
        y = static_cast<uint32_t>(p);
        k += 0x9e3779b9U;
    }
    return x;
}

// Interpolate -log(-log(u)) at u=(word+0.5)*2^-32. Geometric bins
// resolve the tails without rounding extreme draws to 0 or 1 in FP32.
template <typename Table>
inline int32_t gumbel(uint32_t word, Table table) {
    const uint32_t side = word >> 31;
    uint32_t z = ((side ? ~word : word) << 1) | 1;
    uint32_t e = 31;
    for (uint32_t step = 16; step > 0; step >>= 1) {
        if (z < (1U << (32 - step))) {
            z <<= step;
            e -= step;
        }
    }
    const uint32_t i = (side * 32 + e) * 129 + ((z >> 24) & 127);
    const int32_t fraction = (z >> 11) & 8191;
    const int32_t a = table[i], b = table[i + 1];
    return a + (((b - a) * fraction + 4096) >> 13);
}

template <typename Table>
inline uint32_t draw_key(
    uint32_t logit, uint32_t id, uint32_t pos, uint32_t lo, uint32_t hi, float scaled_temperature, Table table) {
    const int32_t g = gumbel(random_word(id, pos, lo, hi), table);
    const float score = __builtin_bit_cast(float, logit) + static_cast<float>(g) * scaled_temperature;
    return key(__builtin_bit_cast(uint32_t, score));
}

}  // namespace sample
