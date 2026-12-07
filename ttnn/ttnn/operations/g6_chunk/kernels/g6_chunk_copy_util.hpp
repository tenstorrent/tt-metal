// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk — local L1 byte mover shared by the row-split and tile-shift writers.
//
// Used only where the NoC cannot move the bytes directly: a source run whose L1 offset is
// not 16-byte aligned (row-split) or an element shift inside a tile (tile-shift). Copies
// at the widest width the three operands allow (word / half-word / byte); bit-exact.

#pragma once

#include <cstdint>

namespace g6_chunk {

inline void l1_copy(uint32_t dst, uint32_t src, uint32_t n_bytes) {
    if (((dst | src | n_bytes) & 3u) == 0) {
        auto* d = reinterpret_cast<volatile uint32_t*>(dst);
        auto* s = reinterpret_cast<volatile uint32_t*>(src);
        for (uint32_t i = 0; i < (n_bytes >> 2); ++i) {
            d[i] = s[i];
        }
    } else if (((dst | src | n_bytes) & 1u) == 0) {
        auto* d = reinterpret_cast<volatile uint16_t*>(dst);
        auto* s = reinterpret_cast<volatile uint16_t*>(src);
        for (uint32_t i = 0; i < (n_bytes >> 1); ++i) {
            d[i] = s[i];
        }
    } else {
        auto* d = reinterpret_cast<volatile uint8_t*>(dst);
        auto* s = reinterpret_cast<volatile uint8_t*>(src);
        for (uint32_t i = 0; i < n_bytes; ++i) {
            d[i] = s[i];
        }
    }
}

}  // namespace g6_chunk
