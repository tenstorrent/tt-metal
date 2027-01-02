// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace draw_rng {
constexpr uint32_t size = 624;
constexpr uint32_t cursor = size;
constexpr uint32_t shard = size + 1;
constexpr uint32_t page = 640 * sizeof(uint32_t);
using Words = volatile tt_l1_ptr uint32_t*;

inline void seed(Words s, uint32_t value) {
    s[0] = value;
    for (uint32_t i = 1; i < size; ++i) {
        value = 1812433253u * (value ^ (value >> 30)) + i;
        s[i] = value;
    }
    s[cursor] = 0;
}

inline uint32_t temper(uint32_t v) {
    v ^= v >> 11;
    v ^= (v << 7) & 0x9d2c5680u;
    v ^= (v << 15) & 0xefc60000u;
    return v ^ (v >> 18);
}

// PyTorch's int64 randint uses the second MT19937 word for a 2^32 range.
// Advance across the discarded candidates as well so reseeding and all future draws match.
inline void generate(Words s, Words out) {
    uint32_t j = s[cursor];
    out[192] = s[shard] * 251;
    for (uint32_t i = 0; i < 1536; ++i) {
        const uint32_t k = (j + 1 == size) ? 0 : j + 1;
        const uint32_t other = j >= 227 ? j - 227 : j + 397;
        const uint32_t bits = (s[j] & 0x80000000u) | (s[k] & 0x7fffffffu);
        const uint32_t v = s[other] ^ (bits >> 1) ^ ((bits & 1) ? 0x9908b0dfu : 0u);
        s[j] = v;
        j = k;
        if (i & 1) {
            const uint32_t word = i >> 1;
            if (word < 512 && word % 128 < 32) {
                out[(word / 128) * 32 + word % 128] = temper(v);
            }
            if (word - 512 < 64) {
                out[128 + word - 512] = temper(v);
            }
        }
    }
    s[cursor] = j;
}
}  // namespace draw_rng
