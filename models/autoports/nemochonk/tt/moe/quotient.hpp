// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// All ten routing probabilities share one denominator. Compute a
// reciprocal with one 32-bit divide and one Newton step. Normalize d
// into [2^30, 2^31). The seed for 2^61 / d has < 2^-14 relative
// error from the two truncated operands and integer division.
// Squaring that error and allowing 2^-28 more for truncating both
// products gives < 2^-27 relative error. The final 23-bit quotient
// can be off by at most one. Check its exact product in both directions.
struct ExpertQuotient {
    uint32_t scale = 0;
    uint32_t d;
    uint32_t reciprocal = 0;

    explicit ExpertQuotient(uint32_t sum) : d((sum >> 2) * 25) {
        if (!d) {
            return;
        }
        while (d < (1u << 30)) {
            d <<= 1;
            ++scale;
        }
        const uint32_t seed = (0xffffffffu / (d >> 15)) << 14;
        const uint32_t correction = 0u - uint32_t((uint64_t(seed) * d) >> 30);
        reciprocal = (uint64_t(seed) * correction) >> 31;
    }

    inline uint32_t fraction(uint32_t remainder) const {
        const uint32_t dividend = remainder << scale;
        const uint64_t target = uint64_t(dividend) << 23;
        const uint32_t q = (uint64_t(dividend) * reciprocal) >> 38;
        const uint64_t product = uint64_t(q) * d;
        if (product > target) {
            return q - 1;
        }
        return q + (target - product >= d);
    }
};
