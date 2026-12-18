// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace sample {

inline uint32_t penalize(
    uint32_t bits, uint32_t history, float presence, float frequency, float repetition, float inverse) {
    if (!history) {
        return bits;
    }
    float logit = __builtin_bit_cast(float, bits);
    logit *= logit > 0.f ? inverse : repetition;
    const uint32_t amount = history & 0x7fffffffU;
    if (amount) {
        // Preserve PyTorch's intermediate FP32 rounding (separate mul/sub ops).
        volatile float cost = frequency * static_cast<float>(amount);
        logit -= cost;
        logit -= presence;
    }
    return __builtin_bit_cast(uint32_t, logit);
}

}  // namespace sample
