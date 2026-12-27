// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace cascade_sample {
// Convert finite BF16 logits to monotonic unsigned keys, larger first.
inline uint32_t ordered(uint32_t b) {
    if ((b & 32767) == 0) {
        b = 0;
    }
    return b & 32768 ? b ^ 65535 : b ^ 32768;
}
inline int32_t q16(uint32_t key) {
    const uint32_t v = key & 32768 ? key ^ 32768 : key ^ 65535;
    const int32_t shift = int32_t((v >> 7) & 255) - 118;
    const uint32_t mantissa = 128 + (v & 127);
    const int32_t mag = shift > 21    ? 0x3fffffff
                        : shift >= 0  ? mantissa << shift
                        : shift <= -8 ? 0
                                      : mantissa >> (-shift);
    return v & 32768 ? -mag : mag;
}
// For centered outputs with maximum in [0,24), choose the
// greatest multiple of 1/8 at or below maximum-16. It lies in
// [-16,8), exactly representable in BF16. Encode directly to
// avoid floating-point instructions on the data movement RISC.
inline uint32_t centered_tail_key(int32_t max_q) {
    const int32_t eighths = (max_q >> 13) - 128;
    if (eighths == 0) {
        return ordered(0);
    }
    const uint32_t mag = eighths < 0 ? -eighths : eighths;
    uint32_t e = mag >= 16 ? 4 : 0;
    e += (mag >> e) >= 4 ? 2 : 0;
    e += (mag >> e) >= 2;
    const uint32_t bits = ((123 + e) << 7) + (mag << (7 - e));
    return ordered(bits | (eighths < 0 ? 32768 : 0));
}
// exp((x-max)/T), fixed point with 40 fractional bits. The table stores
// 2**(-i/4096) in Q31; a power-of-two shift accounts for whole exponents.
inline uint64_t weight(uint32_t key, int32_t peak, uint32_t scale, const volatile uint32_t* lut) {
    uint32_t diff = peak - q16(key);
    uint64_t z = uint64_t(diff) * scale;
    if (z >= (uint64_t(41) << 32)) {
        return 0;
    }
    const uint32_t power = z >> 32;
    return (uint64_t(lut[(uint32_t(z) >> 20)]) << 9) >> power;
}
inline uint64_t fraction(uint64_t x, uint32_t q) { return (x >> 32) * q + ((uint64_t(uint32_t(x)) * q) >> 32); }
inline uint64_t threshold(uint64_t total, uint32_t p) {
    return (total >> 24) * p + (((total & 0xffffff) * p + 0xffffff) >> 24);
}
// Counter-based draw. No mutable state or row index is involved.
inline uint32_t draw(uint32_t seed_lo, uint32_t seed_hi, uint32_t pos) {
    uint32_t x = pos, y = seed_hi, k = seed_lo;
    for (int i = 0; i < 10; i++) {
        const uint64_t t = uint64_t(x) * 0xd256d193U;
        x = uint32_t(t >> 32) ^ k ^ y;
        y = uint32_t(t);
        k += 0x9e3779b9U;
    }
    return x;
}
}  // namespace cascade_sample
