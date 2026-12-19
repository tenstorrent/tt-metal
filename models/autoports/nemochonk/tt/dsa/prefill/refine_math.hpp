// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

namespace pf::refine {
inline auto raw(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }
// Convert an integer with 26 fractional bits to an ordered IEEE FP32
// key. Keep the lower bits until rounding, including the tie-to-even bit.
inline uint32_t ordered_key(int64_t value) {
    if (!value) {
        return 0x80000000u;
    }
    const uint64_t mag = value < 0 ? -value : value;
    uint64_t sig = mag;
    uint32_t exp = 127 + 23 - 26;
    while (sig < (1u << 23)) {
        sig <<= 1;
        --exp;
    }
    uint32_t shift = 0;
    while (sig >= (1u << 24)) {
        sig >>= 1;
        ++exp;
        ++shift;
    }
    if (shift) {
        const auto rest = mag - (sig << shift);
        const auto half = uint64_t(1) << (shift - 1);
        sig += rest > half || (rest == half && (sig & 1));
    }
    const auto bits = ((exp - 1) << 23) + uint32_t(sig);
    return value < 0 ? 0x7fffffffu - bits : 0x80000000u + bits;
}

template <uint32_t Elements>
inline uint32_t channel(uint32_t j) {
#ifdef TILED_INDEX_CACHE
    return j + (j / Elements) * Elements;
#else
    return j;
#endif
}

#ifdef FOUR_HEAD_REFINE
// The product used by score() has 26 fractional bits. Its operands are
// exact signed integers after scaling by 2^13 when exponent >= 121.
// Store a row of four coefficients and a common key exponent bound.
inline int32_t coefficient(uint32_t bits, uint32_t shift) {
    const auto value = static_cast<int32_t>(((bits & 127) | 128) << shift);
    return bits & 0x8000 ? -value : value;
}

inline void prepare(uint32_t q, uint32_t scratch) {
    const auto source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(q);
    auto packed = raw(scratch);
    for (uint32_t i = 0; i < 128; ++i) {
        uint32_t limit = 24;
        for (uint32_t h = 0; h < 4; ++h) {
            const uint32_t bits = source[h * PITCH * 128 + i];
            const uint32_t shift = ((bits >> 7) & 255) - 121;
            if (shift >= 24) {
                limit = 0;
            } else {
                packed[i * 5 + h] = coefficient(bits, shift);
                // Maximum allowed combined shift is 24, inclusive.
                if (limit > 25 - shift) {
                    limit = 25 - shift;
                }
            }
        }
        packed[i * 5 + 4] = limit;
    }
}

inline uint32_t four_scores(uint32_t q, uint32_t k, uint32_t w, uint32_t backup, uint32_t scratch, uint32_t spill = 0) {
    const auto prepared = raw(scratch);
    auto exceptions = raw(spill ? spill : scratch + 2560);
    const auto key = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k);
    uint32_t n = 0;
    int64_t sums[4] = {};
    for (uint32_t j = 0; j < 128; ++j) {
        const uint32_t bits = key[channel<16>(j)];
        const auto shift = ((bits >> 7) & 255) - 121;
        const auto p = prepared + j * 5;
        if (__builtin_expect(shift >= p[4], 0)) {
            exceptions[n++] = j;
            continue;
        }
        const auto y = coefficient(bits, shift);
#pragma GCC unroll 4
        for (uint32_t h = 0; h < 4; ++h) {
            const auto x = static_cast<int32_t>(p[h]);
            sums[h] += static_cast<int64_t>(x) * y;
        }
    }
    // Preserve the reference's per-product truncation and overflow
    // fallback for the uncommon coefficients outside the fast range.
    int64_t mixed = 0;
    for (uint32_t h = 0; h < 4; ++h) {
        int64_t dot = sums[h];
        const auto query = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(q + 256 * PITCH * h);
        for (uint32_t i = 0; i < n; ++i) {
            const auto j = exceptions[i];
            const uint32_t x = query[j], y = key[channel<16>(j)];
            const auto shift = int((x >> 7) & 255) + int((y >> 7) & 255) - 242;
            if (shift > 24) {
                return backup;
            }
            if (shift <= -16) {
                continue;
            }
            const uint32_t prod = ((x & 127) | 128) * ((y & 127) | 128);
            const int64_t mag = shift < 0 ? prod >> -shift : int64_t(prod) << shift;
            dot += (x ^ y) & 0x8000 ? -mag : mag;
        }
        if (dot > 0) {
            const auto weight = raw(w + 4 * mix_offset(PITCH * h))[0] & 65535;
            const auto shift = int((weight >> 7) & 255) - 134;
            if (shift > 1) {
                return backup;
            }
            if (shift <= -55) {
                continue;
            }
            const int64_t raw = dot * ((weight & 127) | 128);
            const auto mag = shift < 0 ? raw >> -shift : raw << shift;
            mixed += weight & 0x8000 ? -mag : mag;
        }
    }
    return ordered_key(mixed);
}
#endif

}  // namespace pf::refine
