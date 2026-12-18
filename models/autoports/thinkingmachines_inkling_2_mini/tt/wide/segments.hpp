// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Packed cold prompts occupy at most sixteen 128-token pages. A bit
// marks the first page of each request. Four words contain a byte of
// trailing padding per page. An ordinary prefix has a zero start mask.
namespace ink::segments {
inline unsigned base(unsigned starts, unsigned row) {
    if (!starts) {
        return 0;
    }
    const unsigned visible = starts & ((2u << (row / 128)) - 1u);
    return 128 * (31 - __builtin_clz(visible));
}
inline bool begins(unsigned starts, unsigned row) { return starts && row % 128 == 0 && ((starts >> (row / 128)) & 1u); }
inline unsigned page_end(const volatile uint32_t* pad, unsigned row) {
    const unsigned page = row / 128;
    const unsigned skip = (pad[page / 4] >> (8 * (page % 4))) & 255;
    return 128 * (page + 1) - skip;
}
}  // namespace ink::segments
