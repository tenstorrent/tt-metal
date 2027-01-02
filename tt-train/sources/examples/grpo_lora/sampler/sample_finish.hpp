// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

namespace sample_finish {
struct Choice {
    uint32_t token;
    uint32_t negative_logp_q22;
};

// The high word of a 64x64 product gives floor(total * uniform) for a Q0.64 draw.
inline uint64_t threshold(uint64_t total, uint64_t uniform) {
    const uint64_t a = total >> 32;
    const uint64_t b = uint32_t(total);
    const uint64_t c = uniform >> 32;
    const uint64_t d = uint32_t(uniform);
    const uint64_t mid = a * d + ((b * d) >> 32);
    return a * c + (mid >> 32) + ((b * c + uint32_t(mid)) >> 32);
}

// Repeated squaring of a Q1.31 mantissa extracts one fractional log2 bit per iteration.
inline int64_t log2_q26(uint64_t x) {
    uint32_t integer = 63;
    while ((x >> 63) == 0) {
        x <<= 1;
        --integer;
    }
    uint64_t mantissa = x >> 32;
    uint32_t fraction = 0;
    for (uint32_t i = 0; i < 26; ++i) {
        const uint64_t square = mantissa * mantissa;
        const uint32_t bit = square >> 63;
        fraction = (fraction << 1) | bit;
        mantissa = square >> (31 + bit);
    }
    return (int64_t(integer) << 26) + fraction;
}

// Each 256-token block has a 40-bit mass. At most 512 blocks leave 15 fractional
// bits for aligning to the global exponent without overflowing a 64-bit sum.
inline uint64_t aligned_mass(const volatile tt_l1_ptr uint32_t* block, uint32_t peak) {
    const uint32_t shift = peak - (block[2] >> 8);
    const uint64_t mass = block[0] | (uint64_t(block[1]) << 32);
    return shift >= 55 ? 0 : (mass << 15) >> shift;
}

inline Choice choose(const volatile tt_l1_ptr uint32_t* blocks, uint32_t count, uint64_t uniform) {
    uint32_t peak = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto* block = blocks + i * 16;
        if (!block[3]) {
            return {0xffffffffu, 0};
        }
        const uint32_t exponent = block[2] >> 8;
        peak = exponent > peak ? exponent : peak;
    }
    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        total += aligned_mass(blocks + i * 16, peak);
    }
    if (!total) {
        return {0xffffffffu, 0};
    }
    uint64_t target = threshold(total, uniform);
    for (uint32_t i = 0; i < count; ++i) {
        const auto* block = blocks + i * 16;
        const uint64_t mass = aligned_mass(block, peak);
        if (target < mass) {
            const int64_t shift = int64_t(peak) - (block[2] >> 8) - 15;
            const int64_t bits = log2_q26(total) - log2_q26(block[3]) + shift * (1 << 26);
            // ln(2) in Q27. Round the Q53 product to Q22.
            const uint32_t nll = bits <= 0 ? 0 : uint32_t((bits * 93032640LL + (1LL << 30)) >> 31);
            return {i * 256 + (block[2] & 255), nll};
        }
        target -= mass;
    }
    return {0xffffffffu, 0};
}
}  // namespace sample_finish
