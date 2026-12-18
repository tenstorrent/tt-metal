// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
// Convert a sigmoid in [0,1] to Q25. Compare in signed Q25 after applying
// the load-balancing offset, but use the original sigmoid for weighting.
uint32_t fixed(uint32_t fp) {
    uint32_t exponent = (fp >> 23) & 255;
    if (exponent < 102) {
        return 0;
    }
    return ((fp & 0x7fffff) | 0x800000) << 2 >> (127 - exponent);
}

// Integer fraction to FP32 without a software FP runtime on the reader RISC.
uint32_t probability(uint32_t x, uint32_t sum) {
    if (!x || !sum) {
        return 0;
    }
    // x/sum * 3.16, scaling both operands to leave space for the remainder.
    uint32_t a = x * 79;
    uint32_t b = (sum >> 2) * 25;
    if (!b) {
        return 0;
    }
    uint32_t exponent = 125;
    while (a < b) {
        a <<= 1;
        --exponent;
    }
    while (a >= b && a - b >= b) {
        a >>= 1;
        ++exponent;
    }
    a -= b;
    uint32_t mantissa = 0;
    for (uint32_t bit = 0; bit < 23; ++bit) {
        a <<= 1;
        mantissa <<= 1;
        if (a >= b) {
            a -= b;
            mantissa += 1;
        }
    }
    return (exponent << 23) | mantissa;
}

template <typename F>
inline void select_experts(uint32_t buffer, F on_selected) {
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 4096);
    int32_t best[10];
    uint32_t top[10] = {};
    for (uint32_t i = 0; i < 10; ++i) {
        best[i] = -2147483647;
    }
    for (uint32_t i = 0; i < 512; ++i) {
        int32_t value = static_cast<int32_t>(fixed(scores[i])) + offsets[i];
        if (value <= best[9]) {
            continue;
        }
        uint32_t j = 9;
        while (j && best[j - 1] < value) {
            best[j] = best[j - 1];
            top[j] = top[j - 1];
            --j;
        }
        best[j] = value;
        top[j] = i;
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i] = top[i];
        sum += fixed(scores[top[i]]);
    }
    on_selected();
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i + 16] = probability(fixed(scores[top[i]]), sum);
    }
    asm volatile("fence" ::: "memory");
}

inline void select_experts(uint32_t buffer) {
    select_experts(buffer, []() {});
}
