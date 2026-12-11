// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// K1 (tbperf) bfp8_b QSA KV cache rows on the RISC-V (decode owner write, prefill pack / gather; tt/kvfmt.py is the
// CPU reference): shared exponent per 16 consecutive dims, 7-bit magnitude + sign, nearest-even, clamp 127 (tt-metal's
// host packer); values are exact in bf16
#pragma once

#include <cstdint>

// K1-3 (QSA_KV_BFP8): bfp8_b magnitude of bf16 h under shared exponent E (as fq_bfp8_one / tt-metal's host packer)
inline __attribute__((unused)) uint32_t bfp8_q(uint32_t h, uint32_t E) {
    const uint32_t e = (h >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const uint32_t full = 0x80 | (h & 0x7F), sh = E - e + 1;
    if (sh > 9) {
        return 0;
    }
    uint32_t q = full >> sh;
    const uint32_t rem = full & ((1u << sh) - 1), half = (1u << sh) >> 1;
    if (rem > half || (rem == half && (q & 1))) {
        q++;
    }
    return q > 127 ? 127 : q;
}
// 16 bf16 (8 words, natural order) -> 16 mantissa bytes at m (sign | magnitude, 0 for 0); returns the shared exponent
inline __attribute__((unused)) uint32_t bfp8_enc16(volatile uint32_t* w, volatile uint8_t* m) {
    uint32_t E = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t a = w[i], e0 = (a >> 7) & 0xFF, e1 = (a >> 23) & 0xFF;
        E = e0 > E ? e0 : E;
        E = e1 > E ? e1 : E;
    }
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t h = (i & 1) ? (w[i >> 1] >> 16) : (w[i >> 1] & 0xFFFF), q = bfp8_q(h, E);
        m[i] = q ? (((h >> 8) & 0x80) | q) : 0;
    }
    return E;
}
// one mantissa byte under shared exponent E -> bf16 (0 below the bf16 normal range, as the decode fake-quant)
inline __attribute__((unused)) uint32_t bfp8_dec(uint32_t m, uint32_t E) {
    const uint32_t q = m & 0x7F;
    if (q == 0) {
        return 0;
    }
    uint32_t L = 0;
    while ((q >> (L + 1)) != 0) {
        L++;
    }
    const int32_t ef = (int32_t)E + (int32_t)L - 6;
    if (ef <= 0) {
        return 0;
    }
    return ((m & 0x80) << 8) | ((uint32_t)ef << 7) | ((q << (7 - L)) & 0x7F);
}
// as bfp8_enc16, the 16 mantissa bytes as 4 words (word-aligned m): inputs loaded once, word stores only
inline __attribute__((unused)) uint32_t bfp8_enc16w(const volatile uint32_t* w, volatile uint32_t* m) {
    uint32_t a[8], E = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        a[i] = w[i];
        const uint32_t e0 = (a[i] >> 7) & 0xFF, e1 = (a[i] >> 23) & 0xFF;
        E = e0 > E ? e0 : E;
        E = e1 > E ? e1 : E;
    }
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t word = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t v = 4 * k + i, h = (v & 1) ? (a[v >> 1] >> 16) : (a[v >> 1] & 0xFFFF), q = bfp8_q(h, E);
            word |= (q ? (((h >> 8) & 0x80) | q) : 0) << (8 * i);
        }
        m[k] = word;
    }
    return E;
}
