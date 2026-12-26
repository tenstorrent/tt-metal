// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Scalar fp32 math for the GDN units' data-movement kernels: the per-head gates (sigmoid, softplus, exp) and the
// per-row reciprocal norms, computed once per item instead of as whole-tile SFPU chains.

#pragma once

#include <cstdint>

namespace gdn_scalar {

inline float from_bits(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v{bits};
    return v.f;
}

inline uint32_t to_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v{f};
    return v.u;
}

inline float from_bf16(uint16_t bits) { return from_bits(uint32_t(bits) << 16); }

// fp32 -> bf16 -> fp32, round to nearest even.
inline float round_bf16(float f) {
    const uint32_t bits = to_bits(f);
    return from_bits((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
}

// e^x: x log2(e) = n + r with |r| <= 0.5, 2^r by a degree-7 polynomial (relative error below 1e-7).
inline float exp(float x) {
    if (x > 88.0f) {
        return from_bits(0x7F800000u);
    }
    if (x < -87.0f) {
        return 0.0f;
    }
    const float t = x * 1.44269504089f;
    const int32_t n = int32_t(t + (t >= 0.0f ? 0.5f : -0.5f));
    const float r = (t - float(n)) * 0.69314718056f;
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * from_bits(uint32_t(n + 127) << 23);
}

// ln(z) for z > 0: z = m 2^e with m in [sqrt(1/2), sqrt(2)), ln m = 2 atanh((m - 1) / (m + 1)) by its odd series.
inline float log(float z) {
    uint32_t bits = to_bits(z);
    int32_t e = int32_t((bits >> 23) & 0xFFu) - 127;
    float m = from_bits((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    const float s = (m - 1.0f) / (m + 1.0f), s2 = s * s;
    float p = 1.0f / 13.0f;
    p = p * s2 + 1.0f / 11.0f;
    p = p * s2 + 1.0f / 9.0f;
    p = p * s2 + 1.0f / 7.0f;
    p = p * s2 + 1.0f / 5.0f;
    p = p * s2 + 1.0f / 3.0f;
    p = p * s2 + 1.0f;
    return 2.0f * s * p + float(e) * 0.69314718056f;
}

// softplus with torch's beta 1, threshold 20.
inline float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float ax = x < 0.0f ? -x : x;
    return (x > 0.0f ? x : 0.0f) + log(1.0f + exp(-ax));
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// 1 / sqrt(x) for x > 0: the bit estimate, then two Newton steps (relative error about 5e-6; soft float).
inline float rsqrt(float x) {
    float y = from_bits(0x5F3759DFu - (to_bits(x) >> 1));
    for (int i = 0; i < 2; ++i) {
        y = y * (1.5f - 0.5f * x * y * y);
    }
    return y;
}

// Element (row, col) of a 32x32 tile in face order.
constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// Sum of squares of row `row` over `tiles` consecutive bf16 tiles at `l1`.
inline float row_sum_squares_bf16(uint32_t l1, uint32_t tiles, uint32_t row) {
    const volatile uint16_t* elements = reinterpret_cast<const volatile uint16_t*>(l1);
    float sum = 0.0f;
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t c = 0; c < 32; ++c) {
            const float x = from_bf16(elements[t * 1024 + face_element(row, c)]);
            sum += x * x;
        }
    }
    return sum;
}

}  // namespace gdn_scalar
