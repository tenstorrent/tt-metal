// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Projection columns are scaled by 64 before the matmul. Only four
// words per head need BF16 for the sigmoid and decay broadcasts.
inline uint16_t half_control(uint16_t raw) {
    const uint32_t sign = raw & 0x8000;
    const uint32_t mag = raw & 0x7fff;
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
}
