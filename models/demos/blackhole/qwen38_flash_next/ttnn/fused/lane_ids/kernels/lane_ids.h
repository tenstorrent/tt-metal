// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids: token ids, accept counts and positions of the lanes on one data-movement core. Ids and counts are integers
// kept as fp32 (below 2^24, so exact); every kernel moves them as bits or converts them here.
#pragma once
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROW_BYTES = 128, FACE_FP32 = 1024, FACE_BF16 = 512;  // a 32-lane row of words; tile faces

FORCE_INLINE uint32_t* words(uint32_t addr) { return reinterpret_cast<uint32_t*>(addr); }
FORCE_INLINE void fence() {
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
}
// The fp32 bits of a small non-negative integer.
FORCE_INLINE uint32_t fp32_of(uint32_t value) {
    if (value == 0) {
        return 0;
    }
    uint32_t exponent = 127 + 23;
    while (!(value & 0x800000)) {
        value <<= 1;
        --exponent;
    }
    return (exponent << 23) | (value & 0x7FFFFF);
}
// The integer of non-negative fp32 bits below 2^24.
FORCE_INLINE uint32_t int_of(uint32_t bits) {
    const uint32_t exponent = bits >> 23;
    return exponent < 127 ? 0 : ((bits & 0x7FFFFF) | 0x800000) >> (127 + 23 - exponent);
}
