// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Projection columns are scaled by 64 before the matmul. The beta and
// dt slots in the control CB carry normal BF16 or encoded binary16.
#ifdef NEMO_GDP_CONTROL
constexpr uint16_t gdp_query_beta = 0x6d80;   // 80 after decoding
constexpr uint16_t gdp_unused_rate = 0xfc80;  // -1024 after decoding
#else
constexpr uint16_t gdp_query_beta = 0x42a0;
constexpr uint16_t gdp_unused_rate = 0xc480;
#endif
inline uint16_t half_control(uint16_t raw) {
    const uint32_t sign = raw & 0x8000;
    const uint32_t mag = raw & 0x7fff;
#ifdef NEMO_GDP_CONTROL
    // Preserve every binary16 mantissa bit before the BF16 copy or
    // broadcast. A 128-code offset keeps finite values normal in BF16.
    return sign | (mag < 0x7c00 ? mag + 128 : mag == 0x7c00 ? 0x7f80 : 0x7fc0);
#else
    if (mag == 0) {
        return raw;
    }
    if (mag >= 0x7c00) {
        return sign | (mag == 0x7c00 ? 0x7f80 : 0x7fc0);
    }
    uint32_t bits = mag + (106u << 10);
    if (mag < 1024) {
        const uint32_t high = 31 - __builtin_clz(mag);
        bits = ((96 + high) << 10) + (mag << (10 - high));
    }
    return sign | ((bits + 3 + ((bits >> 3) & 1)) >> 3);
#endif
}
